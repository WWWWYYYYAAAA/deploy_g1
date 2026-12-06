#!/usr/bin/env python3
"""Independent deployment entry for the November 20 G1 velocity policy.

Own model/configuration, 98-D observations and gait phase; no Cane cache.
Only the low-level transport, state machine, and recording code are shared.
"""
from g1_cane_controller import main


if __name__ == "__main__":
    main(policy_profile="velocity")
