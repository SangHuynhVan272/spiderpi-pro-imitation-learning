"""Read-only camera/status viewer, loopback HTTP, synthetic image only."""
import importlib.util
import json
from pathlib import Path
import time
from urllib.request import urlopen

spec=importlib.util.spec_from_file_location('kit5_home_preview',Path(__file__).resolve().parents[1]/'kit5_arm_act/pi/setup_home.py')
setup=importlib.util.module_from_spec(spec);spec.loader.exec_module(setup)


def test_home_preview_serves_camera_and_joint_state_without_arm_bus():
    preview=setup.Preview(0,mock=True)
    try:
        preview.start();preview.update(phase='testing',positions={'base':492})
        start=time.monotonic()
        while preview.jpeg is None and time.monotonic()-start<5:time.sleep(.02)
        base='http://127.0.0.1:'+str(preview.server.server_port)
        with urlopen(base+'/state') as response:state=json.load(response)
        with urlopen(base+'/frame.jpg') as response:frame=response.read()
        assert state['positions']['base']==492 and state['phase']=='testing'
        assert frame[:2]==b'\xff\xd8' and len(frame)>1000
        with urlopen(base+'/') as response:assert b'KIT5' in response.read()
    finally:preview.close()
