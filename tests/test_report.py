"""The results page and the README table must match the data in results/."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_docs_match_the_data():
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_report.py"), "--check"],
                          capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
