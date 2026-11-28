"""Small runtime utilities for manual control. No SDK/LeRobot or hardware opened."""
import copy
import json
import math
from collections import defaultdict, deque
from pathlib import Path
import threading
import time


class TimingStats:
    def __init__(self, samples=500):
        self.samples = samples
        self.data = defaultdict(lambda: deque(maxlen=samples))
        self.counters = defaultdict(int)
        self.lock = threading.Lock()

    def add(self, name, value):
        with self.lock: self.data[name].append(float(value))

    def count(self, name, amount=1):
        with self.lock: self.counters[name] += amount

    def snapshot(self):
        with self.lock:
            data = {k: sorted(v) for k,v in self.data.items()}
            counters = dict(self.counters)
        return {'samples': {k: {'n':len(v), 'p50':v[len(v)//2],
                    'p95':v[int(.95*(len(v)-1))], 'max':v[-1]} for k,v in data.items() if v},
                'counters':counters}


class AsyncStatus:
    """Latest-only writer; JSON encoding, timing summaries and SD writes stay off the control loop."""
    def __init__(self, path, metrics=None):
        self.path, self.metrics = Path(path), metrics
        self.condition = threading.Condition()
        self.pending, self.stopping, self.error = None, False, None
        self.thread = threading.Thread(target=self._loop, name='status-writer', daemon=True)
        self.thread.start()

    def submit(self, state):
        snapshot = copy.deepcopy(state)
        with self.condition:
            self.pending = snapshot
            self.condition.notify()

    def _loop(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending is not None or self.stopping)
                if self.pending is None and self.stopping: return
                state, self.pending = self.pending, None
            start = time.perf_counter()
            try:
                if self.metrics: state['timing'] = self.metrics.snapshot()
                temp = self.path.with_suffix('.tmp')
                temp.write_text(json.dumps(state, indent=2) + '\n')
                temp.replace(self.path)
            except OSError as error:
                self.error = str(error)
            if self.metrics: self.metrics.add('status_write_ms', (time.perf_counter()-start)*1000)

    def close(self, final_state):
        self.submit(final_state)
        with self.condition:
            self.stopping = True
            self.condition.notify()
        self.thread.join(timeout=3)


class VelocityRamp:
    """Limit acceleration in physical units; L1 is an optional fine-positioning modifier."""
    def __init__(self, linear_speed=6., gripper_speed=125., acceleration=120.,
                 gripper_acceleration=2500., slow_factor=.25):
        self.linear_speed, self.gripper_speed = linear_speed, gripper_speed
        self.acceleration, self.gripper_acceleration = acceleration, gripper_acceleration
        self.slow_factor = slow_factor
        self.reset()

    def reset(self):
        self.velocity = dict(x=0., y=0., z=0., gripper=0.)

    def step(self, rates, dt, slow=False):
        dt = min(max(dt, 0.), .04)
        scale = self.slow_factor if slow else 1.
        target = {a: rates.get(a,0.)*self.linear_speed*scale for a in 'xyz'}
        delta = {a: target[a]-self.velocity[a] for a in 'xyz'}
        length = math.sqrt(sum(d*d for d in delta.values()))
        factor = min(1., self.acceleration*dt/length) if length else 1.
        for a in 'xyz': self.velocity[a] += delta[a]*factor
        grip_target = rates.get('gripper',0.)*self.gripper_speed*scale
        limit = self.gripper_acceleration*dt
        self.velocity['gripper'] += min(max(grip_target-self.velocity['gripper'], -limit), limit)
        return {a:self.velocity[a]/self.linear_speed for a in 'xyz'} | {
            'gripper':self.velocity['gripper']/self.gripper_speed}


class FixedRate:
    """Absolute deadlines avoid drift caused by repeated `now - last >= period` polls."""
    def __init__(self, hz, start=None):
        self.period = 1./hz
        self.next = (time.monotonic() if start is None else start) + self.period

    def wait(self, stop_event, metrics=None):
        now = time.monotonic()
        if now > self.next:
            missed = int((now-self.next)//self.period)
            if metrics:
                metrics.add('deadline_late_ms', (now-self.next)*1000)
                metrics.count('missed_periods', missed)
            self.next += (missed+1)*self.period
            return
        stop_event.wait(self.next-now)
        self.next += self.period
