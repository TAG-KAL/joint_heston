import json

import pytest

from validation.generate import BUDGETS


def _load():
    if not BUDGETS.exists():
        return None
    return json.loads(BUDGETS.read_text())


_DATA = _load()


def check(key, error):
    """Assert ``error`` is within the stored ratcheted budget for ``key``."""
    if _DATA is None:
        pytest.skip("No budgets: run `python -m validation.generate budgets`")
    stored = _DATA["errors"].get(key)
    if stored is None:
        pytest.skip(f"No budget for {key}: regenerate budgets")
    allowed = max(_DATA["headroom"] * stored, _DATA["floor"])
    assert error <= allowed, (
        f"{key}: error {error:.3e} exceeds budget {allowed:.3e} "
        f"(measured {stored:.3e} at {_DATA['provenance']['commit']})"
    )
