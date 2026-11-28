# Security and local access

This is an operator-controlled robotics research tool. Use SSH key authentication and verify the Pi's host key. The host's ZMQ sockets have no authentication: keep the robot on a direct cable or a trusted private network, never an untrusted one.

Keep `kit5_arm_act/config.env`, the `calibration/` folders and all run outputs private. Remove addresses, host and account names, local paths and identifiable camera content from logs you share. Never attach private keys or passwords.

Report a vulnerability through the hosting service's private vulnerability reporting when it is enabled, or through an agreed private channel, before publishing details.
