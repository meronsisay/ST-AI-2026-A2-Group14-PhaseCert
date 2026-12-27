"""Shared settings of the last tasks of 27 December 2026. See runs/last_2026_12/PLAN.md."""

import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_visits as rv

base, fr, pr, ROOT, MB = rv.base, rv.fr, rv.pr, rv.ROOT, rv.MB
read, write_json, now, sha256 = base.read, base.write_json, base.now, base.sha256
OUT, MODELS = ROOT / "runs/last_2026_12", ROOT / "models/last_2026_12"
DEADLINE = datetime(2026, 12, 28, 6, 0, tzinfo=fr.LOCAL)      # was 27 December 18:00; see the changes at the end of PLAN.md


def clock():
    return datetime.now(fr.LOCAL)


def left():
    return DEADLINE - clock()


@contextmanager
def settings(last_start):
    """Point the runner of the review task at this folder and at the new stop time."""
    with patch.multiple(rv, OUT=OUT, DEADLINE=DEADLINE, LAST_START=last_start):
        yield


def guarded(action, committed, margin):
    """margin: minutes before DEADLINE after which nothing starts any more."""
    last = DEADLINE - timedelta(minutes=margin)
    with settings(last):
        return rv.guarded(action, [OUT / "PLAN.md", ROOT / "tools/last_common.py", *committed])
