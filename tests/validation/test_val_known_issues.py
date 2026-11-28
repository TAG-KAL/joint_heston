"""Defects found by the 2026-11-27 identity audit, pinned as strict xfails.

When a fix lands, the matching test starts passing, and strict=True turns
that into a failure. Then delete the xfail marker so the test guards the fix.
"""

import pytest

known = pytest.mark.xfail(strict=True)

# No open defects: call-price parity moved to test_val_regressions.py.
