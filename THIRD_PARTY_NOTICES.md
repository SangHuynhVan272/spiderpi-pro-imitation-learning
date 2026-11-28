# Third-party components

The MIT license applies to this project's original code and documentation. Dependencies and externally obtained robot software retain their own licenses.

| Component | How it is used | Source/license |
| --- | --- | --- |
| LeRobot | Installed dependency; datasets, ACT implementation, training/rollout APIs | [Upstream repository and Apache-2.0 license](https://github.com/huggingface/lerobot) |
| PyTorch / torchvision | Installed ML dependencies | [PyTorch source and license](https://github.com/pytorch/pytorch) |
| Hugging Face diffusers | Installed Diffusion scheduler dependency | [Source and Apache-2.0 license](https://github.com/huggingface/diffusers) |
| NumPy, OpenCV, PyZMQ, pygame and other Python packages | Installed dependencies | Refer to each installed distribution's license/metadata |
| Hiwonder image, SDK, firmware, kinematics and action assets | Supplied separately by the robot owner/vendor; imported on Pi | [Hiwonder](https://www.hiwonder.com/) and [SpiderPi-Pro public source](https://github.com/Hiwonder/SpiderPi-Pro); obtain applicable terms from the vendor |

Vendor SDK code, compiled kinematics binaries, action files, manuals and firmware are not redistributed here. No vendor license is inferred from a source download or from this project's MIT license. The mathematical arm mapping implements the documented pulse/angle convention and does not bundle vendor executables.

ACT ([Zhao et al., 2023](https://arxiv.org/abs/2304.13705)) is the policy used in [the carry guide](docs/CARRY_GUIDE.md). Its published benchmark results do not constitute performance claims for this robot, camera or collected data.
