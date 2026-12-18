"""Every analysis reproduces its committed outputs from results/ (CPU, about 3 minutes in all; skip with -m "not analyses").

    python -m pytest tests/test_analyses.py -q          # same check as: python reproduce.py analysis --check
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "tests")]
from compare_outputs import compare  # noqa: E402
from reproduce import ANALYSES, PY, env_for  # noqa: E402


@pytest.mark.analyses
@pytest.mark.parametrize("a", ANALYSES, ids=[a["name"] for a in ANALYSES])
def test_analysis_reproduces(a, tmp_path):
    cmd = [PY] + [str(tmp_path) if c == "{out}" else c for c in a["cmd"]]
    r = subprocess.run(cmd, cwd=REPO, env=env_for(a["env"]), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert compare(REPO / a["out"], tmp_path) == []
