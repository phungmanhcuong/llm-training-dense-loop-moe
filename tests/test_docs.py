"""The docs must not drift from the code: links resolve, the README example prints what the README
shows, every option and environment variable has a row in docs/reference.md with the right
default, the commands in the docs parse, and the numbers the docs quote come from the code."""
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import pytest
import torch

import make_dataset
from cli import normalize_args, parser
from model import Model

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REFERENCE = ROOT / "docs" / "reference.md"
PAGES = [
    README,
    ROOT / "CHANGELOG.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "SECURITY.md",
    ROOT / "results" / "SOURCES.md",
    *sorted((ROOT / "docs").glob("*.md")),
]
# GitHub pages that a relative link reaches from docs/results.md; they do not exist on disk.
ON_GITHUB_ONLY = {"../../../releases/latest"}
SCRIPTS = ("src/score_model.py", "scripts/export_release.py", "scripts/make_report.py",
           "src/live_control.py")


def anchors(page):
    text = page.read_text()
    heads = {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-")
             for h in re.findall(r"^#+ (.+)$", text, re.M)}
    return heads | set(re.findall(r'<a id="([^"]+)"', text))


def sections(page):
    """Map each heading of a page to the text under it, up to the next heading."""
    parts = re.split(r"^(#+ .+)$", page.read_text(), flags=re.M)
    return {parts[i].lstrip("# ").strip(): parts[i + 1] for i in range(1, len(parts), 2)}


def table_rows(text):
    """First cell (its first `--option` or `name` in backticks) and second cell of each table row."""
    rows = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) < 2:
            continue
        name = re.match(r"`(--)?([\w-]+)`", cells[0])
        if name:
            rows[name.group(2)] = cells[1]
    return rows


def shown_default(value):
    if value is True:
        return "on"
    if value is False:
        return "off"
    if value is None or value == "":
        return "none"
    if isinstance(value, str):
        return f"`{value}`"
    return str(value)


def options(family):
    return {action.dest: action.default for action in parser(family)._actions if action.dest != "help"}


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_and_images_resolve(page):
    text = page.read_text()
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset|href)="([^"]+)"', text)
    for target in targets:
        if urlparse(target).scheme in {"http", "https", "mailto"} or target in ON_GITHUB_ONLY:
            continue
        path, _, fragment = target.partition("#")
        resolved = (page.parent / path).resolve() if path else page
        assert resolved.exists(), f"{page.name}: broken link {target}"
        if fragment and resolved.suffix == ".md":
            assert fragment in anchors(resolved), f"{page.name}: no anchor #{fragment} in {resolved.name}"


def test_readme_example_prints_what_the_readme_shows():
    blocks = re.findall(r"<!-- output: ([^ ]+) -->\n```text\n(.*?)\n```", README.read_text(), re.S)
    assert len(blocks) == 1
    script, shown = blocks[0]
    assert f"python3 {script}" in README.read_text()
    env = {**os.environ, "PYTHONPATH": ""}
    done = subprocess.run([sys.executable, str(ROOT / script)], capture_output=True, text=True,
                          cwd=ROOT, env=env, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.rstrip() == shown


def test_every_trainer_option_has_a_reference_row_with_its_default():
    loop, moe = options("loop"), options("moe")
    parts = sections(REFERENCE)
    expected = {
        "Both trainers": {k: v for k, v in loop.items() if k in moe},
        "Only `src/train_loop.py`": {k: v for k, v in loop.items() if k not in moe},
        "Only `src/train_moe.py`": {k: v for k, v in moe.items() if k not in loop},
    }
    for heading, wanted in expected.items():
        rows = table_rows(parts[heading])
        assert sorted(rows) == sorted(wanted), heading
        for name, default in wanted.items():
            assert rows[name] == shown_default(default), f"--{name}: docs say {rows[name]}"


@pytest.mark.parametrize("script", SCRIPTS)
def test_every_script_option_has_a_reference_row(script):
    source = (ROOT / script).read_text()
    names = {name.lstrip("-").replace("-", "_")
             for name in re.findall(r"add_argument\(\s*\"([\w-]+)\"", source)}
    assert names
    rows = table_rows(sections(REFERENCE)[f"`{script}`"])
    assert sorted(name.replace("-", "_") for name in rows) == sorted(names)


def test_every_environment_variable_has_a_reference_row():
    import trainer_core

    read = set()
    for path in [*(ROOT / "src").glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        read |= set(re.findall(r"environ\.get\(\"(\w+)\"\)", path.read_text()))
    read |= set(trainer_core.execution_environment(torch.device("cpu"))["environment"])
    assert "CAMPAIGN_INSTANCE_ID" in read and "OMP_NUM_THREADS" in read
    rows = table_rows(sections(REFERENCE)["Environment variables"])
    assert sorted(rows) == sorted(read)


def shell_commands(page):
    """The trainer commands of a page's bash blocks, with VAR="..." lines expanded."""
    for block in re.findall(r"```bash\n(.*?)```", page.read_text(), re.S):
        text = block.replace("\\\n", " ")
        variables = dict(re.findall(r'^(\w+)="([^"]*)"', text, re.M))
        for line in text.splitlines():
            for name, value in variables.items():
                line = line.replace(f"${name}", value)
            words = shlex.split(line, comments=True)
            for family, script in (("loop", "src/train_loop.py"), ("moe", "src/train_moe.py")):
                if script in words:
                    yield page.name, family, words[words.index(script) + 1:]


DOC_COMMANDS = [c for page in PAGES for c in shell_commands(page)]


@pytest.mark.parametrize("page,family,argv", DOC_COMMANDS,
                         ids=[f"{c[0]}-{i}" for i, c in enumerate(DOC_COMMANDS)])
def test_trainer_commands_in_the_docs_are_valid(page, family, argv):
    cli = parser(family)
    # argparse also accepts a shortened option; the docs must spell each one out.
    spelled = {flag for action in cli._actions for flag in action.option_strings}
    assert [word for word in argv if word.startswith("--") and word not in spelled] == []
    normalize_args(cli.parse_args(argv), family)


def test_the_docs_show_the_trainer_commands():
    assert len(DOC_COMMANDS) >= 5
    assert {family for _, family, _ in DOC_COMMANDS} == {"loop", "moe"}


def release_weights(family, *flags):
    argv = ["--fresh", "--layers", "32", "--d", "256", "--dff", "1024", "--heads", "4", "--pos", "rope"]
    args = normalize_args(parser(family).parse_args(argv + list(flags)), family)
    with torch.device("meta"):
        model = Model(args, 122, 18)
    return (sum(p.numel() for p in model.parameters()),
            sum(b.numel() for b in model.buffers()))


def test_numbers_quoted_in_the_readme_come_from_the_code():
    text = README.read_text()
    moe, tables = release_weights("moe", "--experts", "8")
    dense, _ = release_weights("loop")
    assert f"| `moe-32layer-8expert` | {moe:,} |" in text
    assert f"| `dense-32layer` | {dense:,} |" in text
    assert f"count {tables:,} more \"parameters\"" in text
    rescored = {row["model"]: row for row in json.loads((ROOT / "results/rescored_models.json").read_text())}
    assert rescored["moe-32layer-8expert"]["parameters"] == moe + tables
    for name, release in (("moe-32layer-8expert", "moe-32layer-8expert"),
                          ("dense-32layer-half-lr", "dense-32layer")):
        row = rescored[name]
        assert f"| `{release}` | " in text
        assert f"| {row['L_star']} | {100 * row['accuracy']['16']:.1f}% |" in text


def test_numbers_quoted_in_the_guides_come_from_the_code():
    guide = " ".join((ROOT / "docs" / "getting-started.md").read_text().split())
    reference = " ".join(REFERENCE.read_text().split())
    test_rows = len(make_dataset.LEVELS) * make_dataset.TEST_PER
    assert f"all {test_rows:,} test rows" in guide and f"all {test_rows:,} test rows" in reference
    assert f"({sum(make_dataset.TRAIN_N.values()):,} rows, about 20 MB)" in guide
    train = ROOT / "data" / "dataset_ladder_v2" / "train.jsonl"
    if train.exists():
        assert round(train.stat().st_size / 1e6) == 20
    assert "exits with code 75" in guide and "75 means `--interrupt_after` was reached" in reference
    assert "return 75" in (ROOT / "src" / "trainer_core.py").read_text()
