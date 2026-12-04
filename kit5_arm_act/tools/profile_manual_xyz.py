"""Profile manual Pad -> IK -> SDK packet offline. Never opens serial, network or a robot.

CPU numbers are measured on this PC. The serial sink is simulated; actual Pi/servo
latency must be measured after reconnecting. Replays the actual control loop with
D-pad, optional L1, gripper, SELECT/X without recording, START and B.
"""
import argparse
import ast
import importlib.util
import json
import math
from pathlib import Path
import shutil
import statistics
import struct
import sys
import threading
import time
import types

ROOT=Path(__file__).resolve().parents[2]


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sdk_serializer():
    path=ROOT/'robot_pi/spiderpi/spiderpi_sdk/common_sdk/common/ros_robot_controller_sdk.py'
    nodes=[]
    for node in ast.parse(path.read_text()).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='crc8_table' for t in node.targets): nodes.append(node)
        if isinstance(node,ast.FunctionDef) and node.name=='checksum_crc8': nodes.append(node)
        if isinstance(node,ast.ClassDef) and node.name=='Board':
            nodes.extend(f for f in node.body if isinstance(f,ast.FunctionDef) and f.name in ('buf_write','bus_servo_set_position'))
    namespace={'struct':struct,'PacketFunction':types.SimpleNamespace(PACKET_FUNC_BUS_SERVO=5)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),namespace)
    return namespace


def stats(values):
    values=sorted(values)
    return dict(n=len(values),p50_ms=statistics.median(values),
                p95_ms=values[int(.95*(len(values)-1))],p99_ms=values[int(.99*(len(values)-1))],max_ms=max(values))


def cpu_benchmark(pad,ik,home,count=10000):
    timings=[]
    for i in range(count):
        if i%60==0: controller=pad.cartesian_from_pose(ik,home)
        rates={'x':math.sin(i*.17)*.4,'y':math.cos(i*.11)*.4,'z':math.sin(i*.13)*.3}
        start=time.perf_counter_ns()
        pad.bounded_cartesian_step(ik,controller,rates,.04)
        timings.append((time.perf_counter_ns()-start)/1e6)
    return stats(timings)


def run_mock(pad,out,home):
    from lerobot_robot_spiderpi.gamepad import PadState
    from lerobot_robot_spiderpi.hardware import ArmBus,MockBoard
    serial=sdk_serializer()
    packets=[]
    class Port:
        def write(self,data):
            packets.append((time.monotonic(),bytes(data)))
            return len(data)
    class Board(MockBoard):
        def __init__(self):
            super().__init__()
            self.positions={21+i:float(home[j]) for i,j in enumerate(('base','shoulder','elbow','wrist','gripper'))}
            self.goals=dict(self.positions)
            self.speed={k:0. for k in self.positions}
            self.servo_position={}
            self.port=Port()
        def buf_write(self,func,data): return serial['buf_write'](self,func,data)
        def bus_servo_set_position(self,duration,positions):
            super().bus_servo_set_position(duration,positions)
            serial['bus_servo_set_position'](self,duration,positions)
        def bus_servo_stop(self,ids):
            super().bus_servo_stop(ids)
            self.buf_write(5,[3,len(ids),*ids])
    class Bus(ArmBus):
        def __init__(self,*a,**kw): super().__init__(mock=True,read_retries=1)
        def connect(self): self.board=Board();self.last=self.read()
    phases=[]
    class Pad:
        def __init__(self): self.state=PadState();self.finish=threading.Event()
        def start(self):
            self.start_time=time.monotonic()
            self.thread=threading.Thread(target=self.loop,daemon=True)
            self.thread.start()
            while not self.state.snapshot()['connected']: time.sleep(.001)
        def loop(self):
            previous=None
            while not self.finish.is_set():
                elapsed=time.monotonic()-self.start_time
                hats=[(0,0)];buttons=[0]*12
                if elapsed<.25: phase='neutral'
                elif elapsed<.65: phase='dpad_normal';hats=[(0,1)]
                elif elapsed<.9: phase='release'
                elif elapsed<1.3: phase='dpad_slow';hats=[(0,1)];buttons[4]=1
                elif elapsed<1.5: phase='release'
                elif elapsed<1.8: phase='gripper_close';buttons[7]=1
                elif elapsed<2.: phase='release'
                elif elapsed<2.15: phase='select_no_recorder';buttons[8]=1
                elif elapsed<2.3: phase='x_no_recorder';buttons[3]=1
                elif elapsed<2.55: phase='release'
                elif elapsed<2.65: phase='home';buttons[9]=1
                elif elapsed<2.85: phase='homing'
                else: phase='stop';buttons[1]=1
                if phase!=previous:
                    phases.append({'phase':phase,'at':time.monotonic()})
                    previous=phase
                self.state.update(name='USB WirelessGamepad (software simulation)',axes=[0.]*4,buttons=buttons,hats=hats)
                self.finish.wait(.01)
        def snapshot(self): return self.state.snapshot()
        def close(self): self.finish.set();self.thread.join(1)
    pad.main(['--control','xyz','--runtime-dir',str(out),'--duration-s','5'],
             pad_factory=Pad,bus_factory=Bus,vendor_check=False)
    state=json.loads((out/'pad_test_state.json').read_text())
    assert state['control']=='cartesian_xyz' and not state['recording']
    assert state['phase']=='stopped' and state['reason']=='B pressed: stop session'
    assert state['home']==home
    motion=[(t,p) for t,p in packets if p[2]==5 and p[4]==1]
    def phase_packets(name):
        i=next(i for i,phase in enumerate(phases) if phase['phase']==name)
        start=phases[i]['at'];end=phases[i+1]['at'] if i+1<len(phases) else math.inf
        return [(t,p) for t,p in motion if start<=t<end]
    assert not phase_packets('select_no_recorder')
    assert not phase_packets('x_no_recorder')
    assert len(phase_packets('home'))==1
    assert phase_packets('dpad_normal') and phase_packets('dpad_slow')
    # Decode the actual SDK packets to check targets, including two or more arm joints changing for Y.
    def goals(packet):
        data=packet[4:-1]
        return {servo:pulse for servo,pulse in struct.iter_unpack('<BH',data[4:])}
    normal=phase_packets('dpad_normal')
    assert sum(goals(normal[-1][1])[21+i]!=home[j] for i,j in enumerate(('base','shoulder','elbow','wrist')))>=2
    def changed_distance(name):
        group=phase_packets(name)
        xyz=[pad.load_kinematics().forward(dict(zip(('base','shoulder','elbow','wrist'),[goals(p)[21+i] for i in range(4)]))) for _,p in group]
        return math.dist(xyz[0][:3],xyz[-1][:3])
    def steady_speed(name):
        group=phase_packets(name)
        group=[entry for entry in group if entry[0]>=group[0][0]+.08]
        model=pad.load_kinematics()
        xyz=[model.forward(dict(zip(('base','shoulder','elbow','wrist'),[goals(p)[21+i] for i in range(4)]))) for _,p in group]
        return math.dist(xyz[0][:3],xyz[-1][:3])/(group[-1][0]-group[0][0])
    after={'source':'actual manual control loop with 100 Hz simulated pad, simulated servo and serial sink',
           'hardware_connected':False,'network_used':False,'recording':False,
           'command_packets':len(motion),'packet_lengths':sorted(set(len(p) for _,p in motion)),
           'dpad_normal_distance_model_cm':changed_distance('dpad_normal'),
           'dpad_l1_distance_model_cm':changed_distance('dpad_slow'),
           'normal_steady_speed_model_cm_s':steady_speed('dpad_normal'),
           'l1_steady_speed_model_cm_s':steady_speed('dpad_slow'),
           'select_x_without_recorder_do_not_home_or_record':True,'start_home_packet_count':1,
           'b_stopped_during_home':True,'home_preserved':True,'timing':state['timing']}
    (out/'mock_packet_trace.json').write_text(json.dumps([{'at':t,'hex':p.hex()} for t,p in packets],indent=2)+'\n')
    return after


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    home=json.loads((ROOT/'kit5_arm_act/calibration/temporary_home_20261114.json').read_text())['home']
    (out/'temporary_home.json').write_text(json.dumps({'home':home,'temporary':True})+'\n')
    pad=load('profile_xyz_runtime',ROOT/'kit5_arm_act/pi/pad_test_kit5.py');ik=pad.load_kinematics()
    mock=run_mock(pad,out,home)
    report={'scope':'OFFLINE PC measurement; no Pi, UART or motor accessed','cpu_ik_and_step':cpu_benchmark(pad,ik,home),
            'mock_control_loop':mock,'uart_24_byte_wire_ms_estimate_at_1_mbps':.24,
            'not_measured':['actual Pi scheduling and serial.write','board command acceptance and motor onset',
                            'wireless radio delay','mechanical backlash/load and geometry calibration']}
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
