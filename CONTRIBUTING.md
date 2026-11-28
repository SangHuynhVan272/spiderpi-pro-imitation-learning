# Contributing

Keep changes portable: use checkout-relative paths, configuration fields and the ignored runtime folders (`data/`, `outputs/`, `logs/`, `evidence/`, `calibration/`, `config.env`). Do not commit account names, SSH keys, network or MAC addresses, measured calibration/HOME, datasets, checkpoints, logs, private documents or discussions.

Before submitting changes:

```bash
python tools/check_public.py --deny-file /path/outside/the/checkout/deny.txt   # optional deny list
python -m pytest -q
```

Compile Pi-facing modules (`kit5_arm_act/pi`, `kit5_walk_act/pi`, `plugins`) with Python 3.11 when changing shared code: the Pi interpreter rejects some syntax that Python 3.12 accepts.

Describe the observable behaviour, the validation and any hardware tests. Software tests do not authorise motion on someone else's robot. Use a new dataset and run name when task conditions change (gait, HOME, camera, track). Compare policies on the same physical trial cases and keep failed trials in the record. Do not report training loss as a robot success rate.
