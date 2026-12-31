import os
import tempfile

os.environ["SCAN_MOIRE_REMOVAL_DATA"] = tempfile.mkdtemp()      # logs of the tests stay out of the real folder

import pytest


@pytest.fixture(autouse=True)
def nothing_kept():
    """Every test does its own work, not what an earlier one has kept."""
    from descreen import engine
    engine._kept.clear()
