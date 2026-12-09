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


def report_module():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_report
    return make_report


EVAL_LINE = ("     2000 loss 4.8895 tr 0.018 trL2+ 0.018 | L2 0.005 L3 0.005 L4 0.009 L5 0.009 L6 0.008 "
             "L8 0.007 L10 0.007 L12 0.007 L16 0.007 | L*=0 | 529s")


def test_an_evaluation_line_gives_step_loss_accuracies_and_lstar():
    step, loss, pairs, lstar = report_module().parse_eval_line(EVAL_LINE)
    assert (step, loss, lstar) == (2000, 4.8895, 0)
    assert pairs == [("2", "0.005"), ("3", "0.005"), ("4", "0.009"), ("5", "0.009"), ("6", "0.008"),
                     ("8", "0.007"), ("10", "0.007"), ("12", "0.007"), ("16", "0.007")]


def test_the_accuracies_are_the_first_part_that_is_followed_by_lstar():
    parse = report_module().parse_eval_line
    assert parse(" 7 loss 1.5 x | aux 0.1 | L2 0.5 | note | L3 0.25 L4 1.0| L*=3 | L5 0.1 | L*=9") == (
        7, 1.5, [("3", "0.25"), ("4", "1.0")], 3)
    assert parse(" 7 loss 1.5 | L2 0.5L3 0.25 | L*=2") == (7, 1.5, [("2", "0.5"), ("3", "0.25")], 2)


@pytest.mark.parametrize("line", [
    "step 2000 of 60000",                      # not an evaluation line
    "2000 loss 4.8 | L2 0.5 | L*=0",           # no leading space
    " 2000 loss 4.8 | L2 0.5 | 529s",          # no L*
    " 2000 loss 4.8 | L2 0.5 |L*=0",           # no space before L*
    " 2000 loss 4.8 |L2 0.5 | L*=0",           # no space after the bar
    " 2000 loss 4.8 | L2 0.5  L3 0.5 | L*=0",  # two spaces between accuracies
    " 2000 loss 4.8 | L2 0.5 moe 0.1 | L*=0",  # something else among the accuracies
    " 2000 loss 4.8 | | L*=0",                 # no accuracies
    " 2000 loss 4.8 | L2 0.5",                 # cut short
])
def test_other_lines_are_not_evaluation_lines(line):
    assert report_module().parse_eval_line(line) is None


def test_a_long_line_that_is_not_an_evaluation_line_is_skipped(tmp_path):
    # The single pattern used before needed time that grew with the square of the length of such a line.
    log = tmp_path / "long.log"
    log.write_text(" 1 loss " + "1" * 200_000 + "|\n" + " 1 loss 1 " + "| L2 0.5 " * 50_000 + "| L*=x\n")
    assert report_module().load_log(log) == {}


def test_load_log_reads_every_evaluation_line_of_a_shipped_log():
    path = ROOT / "results" / "logs" / "dense-16layer-low-lr.log"
    rows = report_module().load_log(path)
    assert len(rows) == sum(" loss " in line and "| L*=" in line for line in path.read_text().splitlines())
    first = rows[min(rows)]
    assert sorted(first) == ["L_star", "acc", "loss", "step"]
    assert list(first["acc"]) == report_module().RUNGS
