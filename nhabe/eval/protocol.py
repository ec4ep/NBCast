"""Constants fixed by the user's decisions (D-15, D-29). Pinned by tests/test_locked_constants.py (C11)."""

from __future__ import annotations

N_LEADS = 20
LEAD_MINUTES = 10
THRESHOLDS = (1.0, 5.0, 10.0, 20.0, 30.0, 50.0)  # mm/h, inclusive (>=); 50 only in the appendix
APPENDIX_THRESHOLDS = (50.0,)
TABLE_LEADS = (1, 3, 6, 12, 18)  # +10/+30/+60/+120/+180 min in the main table
PRIMARY_THRESHOLD = 10.0
PRIMARY_LEADS = tuple(range(7, 19))  # P = mean CSI(>=10 mm/h) over +70 ... +180 min

BOOTSTRAP_BLOCK_DAYS = 5
BOOTSTRAP_SENSITIVITY_BLOCKS = (3, 7)
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 0
