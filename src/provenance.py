"""Content hashes that say which data, code and settings a run used."""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def valid_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def changed_keys(left, right):
    # 🟢 Missing and explicitly null are different declarations.
    return sorted(
        key for key in set(left) | set(right)
        if key not in left or key not in right or left[key] != right[key]
    )



def source_manifest(family="loop"):
    root = Path(__file__).resolve().parent
    names = [
        "trainer_core.py", "model.py", "cli.py", "evaluation.py", "provenance.py",
        "metrics.py", "live_control.py", "durable_io.py",
        "train_loop.py" if family == "loop" else "train_moe.py",
    ]
    if family != "loop":
        names.append("moe_block.py")
    # 🟢 An unrelated family's entry point is not an executable dependency.
    return {name: sha256_file(root / name) for name in names}
