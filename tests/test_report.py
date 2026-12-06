"""The results page and the README table must match the data in results/."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_docs_match_the_data():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_report.py"), "--check"],
                          capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


def test_each_seed_log_holds_one_run():
    # A log built by matching file names on a prefix once mixed seed 31337000 into seed 31337.
    for path in sorted((ROOT / "results" / "moe_16expert_seeds").glob("seed_*.log")):
        seeds = set(re.findall(r'(?:"seed": |[ ,]seed=)(\d+)', path.read_text()))
        assert seeds == {path.stem.removeprefix("seed_")}, (path.name, seeds)


def test_a_logged_lstar_that_skips_a_failed_length_is_refused(tmp_path):
    # The old trainer took L* as the longest length at 95% or better. Here length 3 fails, so
    # by the definition in the docs L* is 2, not the logged 6.
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_report

    log = tmp_path / "old.log"
    log.write_text("     1000 loss 0.5000 tr 0.900 | L2 0.990 L3 0.900 L4 0.960 L5 0.960 L6 0.960 "
                   "L8 0.500 L10 0.100 L12 0.050 L16 0.010 | L*=6 | 10s\n")
    with pytest.raises(ValueError, match=r"logged L\* 6, but the accuracies give 2"):
        make_report.load_log(log)
