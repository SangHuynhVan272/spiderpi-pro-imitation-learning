#!/usr/bin/env python3
"""Standalone Pi XYZ: sticks/D-pad, optional L1 slow, R1/R2, START, B.

Uses saved temporary HOME. No legs, camera or data collection; SELECT/X inactive.
"""
import sys
from pad_test_kit5 import main

if __name__ == '__main__':
    sys.argv[1:1] = ['--control', 'xyz']
    main()
