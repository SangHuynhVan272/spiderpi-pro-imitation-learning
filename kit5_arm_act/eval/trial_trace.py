"""Passive, bounded trace of observations, commands, real acknowledgements and model input."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import threading
import time
import numpy as np

IMAGE_EVERY = max(1, int(os.environ.get('KIT5_TRACE_IMAGE_EVERY', '8')))  # was 30 (2 s) until 18/11


class TrialTrace:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.queue = queue.Queue(maxsize=256)
        self.dropped = 0
        self.error = None
        self.phase = 'setup'
        self.observations = self.commands = self.actual_acks = self.model_inputs = 0
        self.last_ack = None
        self.worker = threading.Thread(target=self._write, daemon=True, name='trial-evidence')
        self.worker.start()

    def submit(self, event, image=None, arrays=None):
        event = dict(unix_s=time.time(), monotonic_s=time.monotonic(), phase=self.phase, **event)
        try:
            self.queue.put_nowait((event, image, arrays))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            from PIL import Image
            with (self.directory / 'ticks.jsonl').open('w') as stream:
                while True:
                    item = self.queue.get()
                    if item is None: break
                    event, image, arrays = item
                    if image is not None:
                        filename = 'observation-%06d.png' % event['observation_index']
                        Image.fromarray(image).save(self.directory / filename)
                        event['rgb_image'] = filename
                    if arrays:
                        filename = 'model-input-%02d.npz' % event['model_input_index']
                        np.savez(self.directory / filename, **arrays)
                        event['model_input_file'] = filename
                    stream.write(json.dumps(event) + '\n')
                    if event['kind'] == 'command': stream.flush()
        except Exception as error:
            self.error = str(error)

    def close(self):
        if self.worker.is_alive():
            try: self.queue.put(None, timeout=5)
            except queue.Full: self.error = 'Trace queue did not drain'
            self.worker.join(timeout=10)
        summary = dict(observations=self.observations, commands=self.commands,
                       unique_real_acknowledgements=self.actual_acks, model_inputs=self.model_inputs,
                       dropped_events=self.dropped, error=self.error, writer_finished=not self.worker.is_alive(),
                       note='Command return in pipelined mode is a request, not an acknowledgement. '
                            'Only host_ack events record the unique echoed host command id and _sent values.')
        (self.directory / 'trace_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return summary


def instrument_trace(trace):
    """Wrap existing trial instrumentation; return values and target values are preserved."""
    import torch
    from lerobot_robot_spiderpi.spiderpi_arm_client import SpiderPiArmClient
    from lerobot.rollout.inference.sync import SyncInferenceEngine
    from lerobot.rollout.strategies.base import BaseStrategy

    receive = SpiderPiArmClient._receive
    def traced_receive(self, *args, **kwargs):
        result = receive(self, *args, **kwargs)
        header = getattr(self, 'last_header', {})
        command_id = header.get('_command_id')
        if result and command_id and command_id != trace.last_ack and header.get('_sent') is not None:
            trace.last_ack = command_id
            trace.actual_acks += 1
            trace.submit(dict(kind='host_ack', command_id=command_id, acknowledged=header['_sent'],
                              state=dict(self.last_state), host=dict(header)))
        return result
    SpiderPiArmClient._receive = traced_receive

    observe = SpiderPiArmClient.get_observation
    def traced_observe(self):
        observation = observe(self)
        index = trace.observations
        trace.observations += 1
        image = observation.get('arm')
        # A few initial frames, then one every IMAGE_EVERY observations (8 = ~0.5 s at 15 Hz); all numeric ticks
        # are retained.
        save_image = index < 8 or index % IMAGE_EVERY == 0
        trace.submit(dict(kind='observation', observation_index=index,
                          state={k:float(v) for k,v in observation.items() if k.endswith('.pos')},
                          camera_shapes={k:list(v.shape) for k,v in observation.items() if isinstance(v,np.ndarray)},
                          host=dict(self.last_header)),
                     image=image.copy() if save_image and image is not None else None)
        return observation
    SpiderPiArmClient.get_observation = traced_observe

    send = SpiderPiArmClient.send_action
    def traced_send(self, action, **extra):
        result = send(self, action, **extra)
        trace.commands += 1
        trace.submit(dict(kind='command', command_index=trace.commands,
                          command_id=f'{self.command_prefix}:{self.command_number}',
                          requested={k:float(v) for k,v in action.items()},
                          returned={k:float(v) for k,v in result.items()},
                          returned_is_acknowledged=not (self.config.pipelined and not extra),
                          options=extra, state=dict(self.last_state),
                          last_acknowledged_command=self.last_header.get('_command_id'),
                          last_acknowledged_targets=self.last_header.get('_sent')))
        return result
    SpiderPiArmClient.send_action = traced_send

    get_action = SyncInferenceEngine.get_action
    def traced_action(self, obs_frame):
        original_preprocessor = self._preprocessor
        def capture(batch):
            prepared = original_preprocessor(batch)
            if trace.model_inputs < 2:
                arrays = {str(k):v.detach().cpu().numpy().copy() for k,v in prepared.items() if torch.is_tensor(v)}
                trace.submit(dict(kind='model_input', model_input_index=trace.model_inputs,
                                  preceding_observation_index=trace.observations-1,
                                  shapes={k:list(v.shape) for k,v in arrays.items()}), arrays=arrays)
                trace.model_inputs += 1
            return prepared
        self._preprocessor = capture
        try: return get_action(self, obs_frame)
        finally: self._preprocessor = original_preprocessor
    SyncInferenceEngine.get_action = traced_action

    run = BaseStrategy.run
    def traced_run(self, context):
        trace.phase = 'policy'
        try: return run(self, context)
        finally: trace.phase = 'teardown'
    BaseStrategy.run = traced_run
