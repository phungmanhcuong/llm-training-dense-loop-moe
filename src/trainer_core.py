"""The training run: data loading, optimizer, warm start, checkpoints, remote copies and the loop.

The model is in model.py, the command-line settings in cli.py, the evaluation in evaluation.py
and the content hashes in provenance.py. Their public names are still importable from here.
"""
from contextlib import nullcontext
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
import uuid

import torch
from torch.nn import functional as F

from cli import normalize_args, parser
from durable_io import atomic_json, atomic_write, fsync_directory
from evaluation import LADDER, diagnostic_flags, evaluate
from live_control import apply_control, consume_control
from metrics import contiguous_Lstar, final_Lstar
from model import Block, Model, apply_rope, rope_tables
from provenance import changed_keys, json_sha256, sha256_file, source_manifest, valid_sha256

__all__ = [
    "Block", "COHORT", "LADDER", "Model", "Remote", "SCHEMA", "WARM_RECORD_SCHEMA",
    "apply_rope", "changed_keys", "diagnostic_flags", "effective_config", "evaluate",
    "execution_environment", "json_sha256", "load_checkpoint_snapshot", "load_data",
    "normalize_args", "optimizer_for", "parser", "plain_state", "restore_checkpoint",
    "rope_tables", "run", "scientific_identity", "sha256_file", "source_manifest",
    "valid_sha256", "validate_warm_record", "warm_start_from",
]

# 🟡 Deploy this revision separately; do not replace imported files beneath live jobs.
# Checkpoint container schema 3 is retained so completed arm-A parents remain readable.
# Warm records have their own version. Source-strict resume still rejects a code change.
SCHEMA = 3
WARM_RECORD_SCHEMA = 1
COHORT = "loop-warm-review-v4"


def load_checkpoint_snapshot(path, expected_sha256=""):
    # 🔴 Hashing a pathname AFTER torch.load can attribute weights to a replacement
    # file. Deserialize the same bytes that were hashed, and verify a supplied pin
    # BEFORE unpickling. Atomic replacement of the pathname cannot split these reads.
    # 🟡 This costs one serialized-checkpoint buffer in host memory. Files must be
    # immutable published artifacts, not concurrently modified in place.
    # weights_only=True: tensors, containers and numbers only, so a replaced file cannot run code.
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("checkpoint does not match expected parent sha256")
    value = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise ValueError("checkpoint must be an object")
    return value, digest


def execution_environment(device):
    # 🟡 A compatibility fingerprint is not proof of numerical reproducibility.
    # Matching environments can still execute nondeterministic kernels.
    gpu = None
    driver = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = {
            "name": properties.name,
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory": properties.total_memory,
            "multiprocessors": properties.multi_processor_count,
        }
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=10,
            )
            driver = sorted(set(result.stdout.strip().splitlines()))
        except (OSError, subprocess.SubprocessError):
            driver = None
    return {
        "python": sys.version,
        "torch": str(torch.__version__),
        "torch_git": getattr(torch.version, "git_version", None),
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device_type": device.type,
        "gpu": gpu,
        "driver_versions": driver,
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "sdpa_flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
        "sdpa_mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
        "sdpa_math_enabled": torch.backends.cuda.math_sdp_enabled(),
        "environment": {
            name: os.environ.get(name)
            for name in (
                "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED",
                "TORCHINDUCTOR_CACHE_DIR", "TORCHINDUCTOR_FX_GRAPH_CACHE",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            )
        },
    }


_INT_ONLY = {int}


def _check_row(split, index, row, eq):
    """Raise the first fault of one dataset row: its length, then its input, then its label."""
    length, x, y = row["L"], row["x"], row["y"]
    if (type(length) is not int or length not in LADDER or not isinstance(x, list)
            or len(x) != length + 1):
        raise ValueError(f"{split}:{index}: invalid length")
    body = x[:-1]
    # Every token must be a plain int (not a bool or a float) in [0, 120).
    if type(x[-1]) is not int or x[-1] != eq or set(map(type, body)) != _INT_ONLY or not (
        0 <= min(body) and max(body) < 120
    ):
        raise ValueError(f"{split}:{index}: invalid input")
    if type(y) is not int or not 0 <= y < 120:
        raise ValueError(f"{split}:{index}: invalid label")
    return length, x, y


def _split_tensors(split, rows, eq, pad, seq):
    """Check every row, then build the padded inputs, labels and lengths in one call each."""
    padded, labels, lengths = [], [], []
    for index, row in enumerate(rows):
        length, x, y = _check_row(split, index, row, eq)
        padded.append(x + [pad] * (seq - len(x)))
        labels.append(y)
        lengths.append(length)
    return (torch.tensor(padded, dtype=torch.long), torch.tensor(labels, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long))


def load_data(directory, limit=0):
    directory = Path(directory)
    with open(directory / "meta.json") as stream:
        meta = json.load(stream)
    if meta["levels"] != LADDER or meta["vocab"] != 122 or meta["EQ"] != 120 or meta["PAD"] != 121:
        raise ValueError("unexpected S5 ladder metadata")
    if meta["max_L"] != 16:
        raise ValueError("unexpected maximum length")
    seq = meta["max_L"] + 2
    data = {}
    hashes = {name: sha256_file(directory / name)
              for name in ("train.jsonl", "test.jsonl", "meta.json")}
    # 🟡 Dataset publication must remain immutable during hashing and reading.
    # The independent dataset gate checks composition and disjointness separately.
    for split in ("train", "test"):
        with open(directory / f"{split}.jsonl") as stream:
            rows = [json.loads(line) for line in stream]
        if split == "train" and limit:
            rows = rows[:limit]
        if not rows:
            raise ValueError(f"empty {split}")
        data[split] = _split_tensors(split, rows, meta["EQ"], meta["PAD"], seq)

    if set(data["test"][2].tolist()) != set(LADDER):
        raise ValueError("test set is missing a planned rung")
    lengths = data["test"][2].tolist()
    order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    manifest = {
        "format": "hex-msb-first-right-zero-padding-v1",
        "order": "ascending-L-then-original-jsonl-row-zero-based",
        "item_count": len(order),
        "row_indices": order,
        "test_sha256": hashes["test.jsonl"],
    }
    # 🟢 Preserve seed-independent length-major, then original-file item order.
    manifest["mapping_sha256"] = json_sha256(manifest)
    return meta, data, hashes, manifest


def optimizer_for(model, args):
    if args.family == "loop" and args.decay_norms:
        # 🟡 Preserve the declared treatment: ALL Loop parameters receive decay.
        groups = [{"params": list(model.parameters()), "weight_decay": args.wd}]
        names = [[name for name, _ in model.named_parameters()]]
    else:
        decayed, undecayed, dn, un = [], [], [], []
        for name, value in model.named_parameters():
            if value.ndim < 2 or "router" in name:
                undecayed.append(value)
                un.append(name)
            else:
                decayed.append(value)
                dn.append(name)
        groups = [
            {"params": decayed, "weight_decay": args.wd},
            {"params": undecayed, "weight_decay": 0.0},
        ]
        names = [dn, un]
        print(f"AdamW groups: {len(dn)} decayed (wd={args.wd}) | "
              f"{len(un)} NOT decayed (1-D params and every router)", flush=True)
    return torch.optim.AdamW(
        groups, lr=args.lr, betas=(0.9, 0.98), fused=args.fused
    ), names


def effective_config(args):
    operational = {
        "out", "ckpt_dir", "resume", "fresh", "legacy_resume", "s3_uri", "s3_secs",
        "dev", "interrupt_after", "stop_requested", "bench", "bench_skip",
        "allow_environment_change", "warm_from", "warm_legacy_schema", "warm_parent_sha256",
    }
    # 🟢 Keep host-local parent paths out of launch_config. The expected digest is a
    # loader assertion, not a second editable scientific record. scientific_identity
    # and the validated warm_start record distinguish warm from cold artifacts.
    # 🟡 launch_config alone is deliberately NOT a complete experiment identity.
    return {key: value for key, value in vars(args).items() if key not in operational}


def plain_state(state):
    result = {}
    for name, value in state.items():
        normalized = name.removeprefix("_orig_mod.")
        # 🔴 A dict comprehension silently discarded a colliding compiled/plain key.
        if normalized in result:
            raise ValueError(f"duplicate normalized model key: {normalized}")
        result[normalized] = value
    return result


def scientific_identity(warm):
    if warm is None:
        return {"initialization": "cold"}
    return {
        "initialization": "weights-only-warm",
        "parent_sha256": warm["parent_sha256"],
        "warm_record_sha256": warm["record_sha256"],
    }


def validate_warm_record(record, launch, hashes, sources, legacy=False):
    # 🔴 Previously any truthy object with parent_sha256 could masquerade as provenance.
    # Validate the record's internal claims even when the parent file is unavailable.
    # 🟡 This is consistency/integrity checking, not authentication against someone who
    # can rewrite the entire checkpoint and its hashes. Protected gate storage and the
    # independently supplied expected parent digest remain the trust boundary.
    if not isinstance(record, dict) or record.get("record_schema") != WARM_RECORD_SCHEMA:
        raise ValueError("invalid warm-start record schema")
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    if record.get("record_sha256") != json_sha256(payload):
        raise ValueError("warm-start record integrity mismatch")
    if not valid_sha256(record.get("parent_sha256")):
        raise ValueError("invalid warm-start parent digest")
    if not isinstance(record.get("parent_run_id"), str) or not record["parent_run_id"]:
        raise ValueError("invalid warm-start parent run ID")
    step = record.get("parent_completed_updates")
    if type(step) is not int or step <= 0:
        raise ValueError("invalid warm-start parent update count")
    parent_launch = record.get("parent_launch_config")
    if not isinstance(parent_launch, dict):
        raise ValueError("missing parent launch configuration")
    if record.get("child_launch_config") != launch:
        raise ValueError("warm-start child launch mismatch")
    if record.get("parent_dataset_hashes") != hashes:
        raise ValueError("warm-start dataset record mismatch")
    if record.get("child_source_hashes") != sources:
        raise ValueError("warm-start child source mismatch")
    if record.get("changed_launch_keys") != changed_keys(parent_launch, launch):
        raise ValueError("warm-start changed-key record mismatch")
    # 🟡 Both checks below are schema-3 facts. A schema-2 parent never wrote
    # registered_endpoint_complete, and its step counter runs one ahead of
    # launch_config["steps"]. Under a declared legacy warm start those two named
    # differences are accepted; every other field is still compared exactly.
    if record.get("parent_registered_endpoint_complete") is not True and not legacy:
        raise ValueError("warm-start parent endpoint is not registered complete")
    if parent_launch.get("steps") != step and not (
        legacy and parent_launch.get("steps", -99) + 1 == step
    ):
        raise ValueError("warm-start parent step/config mismatch")
    parent_sources = record.get("parent_source_hashes")
    if not isinstance(parent_sources, dict):
        raise ValueError("missing parent source manifest")
    common = sorted(set(parent_sources) & set(sources))
    if record.get("changed_common_source_files") != [
        name for name in common if parent_sources[name] != sources[name]
    ]:
        raise ValueError("warm-start source-difference record mismatch")
    if record.get("parent_only_source_files") != sorted(set(parent_sources) - set(sources)):
        raise ValueError("warm-start parent source-file record mismatch")
    if record.get("child_only_source_files") != sorted(set(sources) - set(parent_sources)):
        raise ValueError("warm-start child source-file record mismatch")
    if record.get("source_hashes_match") is not (parent_sources == sources):
        raise ValueError("warm-start source-match record mismatch")
    if type(record.get("tensors_loaded")) is not int or record["tensors_loaded"] <= 0:
        raise ValueError("invalid warm-start tensor count")


def warm_start_from(path, model, launch, hashes, sources, expected_sha256="",
                    allow_legacy=False):
    # 🟢 A finished registered parent seeds a NEW trajectory. No state from its opt,
    # sched, gen, torch_rng, cuda_rng, python_rng, step or hist is applied to the child.
    parent, parent_digest = load_checkpoint_snapshot(path, expected_sha256)
    parent_schema = parent.get("schema")
    legacy = False
    if parent_schema != SCHEMA:
        if not (allow_legacy and isinstance(parent_schema, int) and 0 < parent_schema < SCHEMA):
            raise ValueError(
                f"warm-start parent has checkpoint schema {parent_schema!r}, this build writes "
                f"{SCHEMA}. Pass --warm_legacy_schema to accept a strictly older schema; the "
                f"difference is then recorded in warm_start.parent_schema."
            )
        legacy = True
    if parent.get("dataset_hashes") != hashes:
        raise ValueError("warm-start parent was trained on a different dataset")
    # 🔴 MEASURED, 2026-09-12: a sparse-MoE parent is NOT reusable for a dense/Loop child,
    # and collapsing its experts is not a fix. Arm D seed 2024 (experts=16, topk=2, L*=12)
    # was merged into one dense FFN per block using that run's OWN router usage counts
    # (weights 0.0197-0.1453 against a 0.0625 uniform). The merge loads cleanly --
    # strict=True OK, 151,504,384 -> 25,302,528 params -- and the result is AT CHANCE
    # (1/120 = .0083) on every rung of the ladder:
    #     arm D as trained : L2 .998  L4 .999  L8 .998  L12 .956  L16 .838   L* = 12
    #     merged dense     : L2 .005  L4 .002  L8 .007  L12 .009  L16 .004   L* =  0
    # GELU sits between fc1 and fc2, so averaging expert WEIGHTS is not averaging expert
    # FUNCTIONS, and top-2 routing is input-dependent. Refuse loudly rather than offer a
    # merge that returns a checkpoint-shaped object with none of the parent's behaviour.
    # 🟢 The reusable MoE-family parent is a run with --experts 1 (arm A): 326 tensors,
    # key set IDENTICAL to the Loop family, zero missing and zero unexpected.
    parent_state_keys = [k.removeprefix("_orig_mod.") for k in parent["model"]]
    parent_moe = sorted(k for k in parent_state_keys if ".moe." in k)
    if parent_moe and not any(".moe." in k for k in model.state_dict()):
        raise ValueError(
            f"warm-start parent is a sparse MoE model ({len(parent_moe)} expert/router "
            f"tensors, e.g. {parent_moe[0]}) and this child is dense. Expert merging was "
            f"MEASURED to destroy the model (L* 12 -> 0, chance on every rung). Use an "
            f"--experts 1 parent, whose key set matches the child exactly."
        )
    parent_launch = parent.get("launch_config")
    if not isinstance(parent_launch, dict):
        raise ValueError("warm-start parent has no launch configuration")
    step = parent.get("step")
    # 🔴 ckpt_final.pt is only a filename. A stopped/incomplete run also writes it.
    # Check the endpoint, runtime, and intervention history rather than trusting its name.
    if (
        parent.get("complete") is not True
        or (parent.get("registered_endpoint_complete") is not True and not legacy)
        or type(step) is not int or step <= 0
        or (step != parent_launch.get("steps")
            and not (legacy and step == parent_launch.get("steps", -99) + 1))
        or parent.get("completed_updates") != step
        or parent.get("stopped") is not False
        or (parent.get("runtime", {}).get("steps") != step
            and not (legacy and parent.get("runtime", {}).get("steps")
                     == parent_launch.get("steps")))
        or parent.get("runtime", {}).get("stop_requested") is not False
        or any("control_change" in row for row in parent.get("hist", []))
    ):
        raise ValueError("warm-start parent is not a completed registered endpoint")
    if not isinstance(parent.get("source_hashes"), dict):
        raise ValueError("warm-start parent has no source manifest")
    parent_run_id = parent.get("run_id")
    if not isinstance(parent_run_id, str) or not parent_run_id:
        if not legacy:
            raise ValueError("warm-start parent has no run ID")
        # 🟢 Schema 2 predates run_id. Derive one from the parent's own content digest:
        # the sha256 IS the identity of those bytes, so this names the artifact exactly
        # and is reproducible by anyone holding the file. It is marked derived in the
        # record so it is never mistaken for an id the parent process actually emitted.
        parent_run_id = f"derived-sha256-{parent_digest[:32]}"

    state = plain_state(parent["model"])
    target = model.state_dict()
    # 🔴 strict=True checks names/shapes, but permits dtype conversion. A weights-only
    # transfer advertised as exact must not silently quantize/convert its stored state.
    if set(state) != set(target):
        raise ValueError("warm-start model key mismatch")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"warm-start non-tensor model value: {name}")
        if value.shape != target[name].shape:
            raise ValueError(f"warm-start model shape mismatch: {name}")
        if value.dtype != target[name].dtype:
            raise ValueError(f"warm-start model dtype mismatch: {name}")
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError(f"warm-start nonfinite model value: {name}")
    # 🟡 Matching state is NOT a complete architecture/semantics check. Head count,
    # normalization placement, damping and code can change without changing key shapes.
    # Those differences must be reviewed in configuration and source manifests.
    model.load_state_dict(state, strict=True)

    parent_sources = parent["source_hashes"]
    common = sorted(set(parent_sources) & set(sources))
    record = {
        "record_schema": WARM_RECORD_SCHEMA,
        "parent_basename": Path(path).name,
        "parent_sha256": parent_digest,
        "parent_schema": parent_schema,
        "legacy_schema_accepted": legacy,
        "parent_run_id": parent_run_id,
        "parent_completed_updates": step,
        "parent_final_L_star": parent.get("final_L_star"),
        "parent_cohort": parent.get("cohort"),
        "parent_registered_endpoint_complete": True,
        "parent_launch_config": parent_launch,
        "child_launch_config": launch,
        "parent_dataset_hashes": parent["dataset_hashes"],
        "changed_launch_keys": changed_keys(parent_launch, launch),
        "tensors_loaded": len(state),
        "parent_source_hashes": parent_sources,
        "child_source_hashes": sources,
        "source_hashes_match": parent_sources == sources,
        # 🔴 Different family manifests necessarily have different entry-point keys.
        # Separate file-set differences from actual changes in COMMON source files.
        "changed_common_source_files": [
            name for name in common if parent_sources[name] != sources[name]
        ],
        "parent_only_source_files": sorted(set(parent_sources) - set(sources)),
        "child_only_source_files": sorted(set(sources) - set(parent_sources)),
        "parent_execution_segments": parent.get("execution_segments", []),
        "parent_warm_start": parent.get("warm_start"),
    }
    record["record_sha256"] = json_sha256(record)
    validate_warm_record(record, launch, hashes, sources, legacy)
    if not record["source_hashes_match"]:
        # 🟡 Loud and recorded is adequate provenance, not scientific equivalence.
        # Review the actual parent/child source diff and dense K=1 functional parity;
        # hash inequality alone neither proves nor rules out a consequential change.
        print("  [warm] WARNING: parent/child source manifests differ: "
              f"common changed={record['changed_common_source_files']}; "
              f"parent-only={record['parent_only_source_files']}; "
              f"child-only={record['child_only_source_files']}", flush=True)
    return record


def restore_checkpoint(ck, model, opt, sched, generator, args, launch, hashes, sources,
                       group_names):
    if ck.get("schema") != SCHEMA:
        raise ValueError(
            "checkpoint schema mismatch: automatic legacy/source migration is disabled"
        )
    for key, expected in (
        ("launch_config", launch), ("dataset_hashes", hashes),
        ("source_hashes", sources), ("optimizer_group_names", group_names),
    ):
        if ck[key] != expected:
            raise ValueError(f"resume provenance mismatch: {key}")
    warm = ck.get("warm_start")
    if bool(args.warm_from) != (warm is not None):
        raise ValueError("resume warm-start provenance mismatch")
    if warm is not None:
        validate_warm_record(warm, launch, hashes, sources, bool(warm.get('legacy_schema_accepted')))
        if ck.get("scientific_identity") != scientific_identity(warm):
            raise ValueError("resume scientific initialization identity mismatch")
        expected = getattr(args, "warm_parent_sha256", "")
        if expected and expected != warm["parent_sha256"]:
            raise ValueError("resume expected parent differs from warm-start record")
        if Path(args.warm_from).exists():
            if sha256_file(args.warm_from) != warm["parent_sha256"]:
                raise ValueError("resume --warm_from names a DIFFERENT parent than the record")
        else:
            # 🔴 A made-up nonexistent path used to bypass the only content check.
            # Require the independently declared parent digest for this recovery path.
            if not expected:
                raise ValueError("absent warm parent on resume requires --warm_parent_sha256")
            print("  [warm] parent absent; verified expected digest against the "
                  "checkpoint's preserved warm record", flush=True)
    elif ck.get("scientific_identity", scientific_identity(None)) != scientific_identity(None):
        # 🟡 Older schema-3 cold checkpoints lack this redundant field. Their source
        # manifest still must match; this is not permission to migrate old code silently.
        raise ValueError("resume scientific initialization identity mismatch")

    completed = ck["step"]
    if type(completed) is not int or completed < 0:
        raise ValueError("invalid completed-update count")
    model.load_state_dict(plain_state(ck["model"]), strict=True)
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    generator.set_state(ck["gen"].cpu())
    torch.set_rng_state(ck["torch_rng"].cpu())
    if torch.cuda.is_available() and ck["cuda_rng"]:
        if len(ck["cuda_rng"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device-count mismatch")
        torch.cuda.set_rng_state_all([state.cpu() for state in ck["cuda_rng"]])
    random.setstate(ck["python_rng"])
    args.lr = ck["runtime"]["lr"]
    args.steps = ck["runtime"]["steps"]
    args.stop_requested = ck["runtime"]["stop_requested"]
    # 🟢 Runtime interventions persist, including a stop; resume cannot erase them.
    return completed, ck["hist"], ck["grok_step"], ck["cohort"]


class Remote:
    def __init__(self, args):
        self.args = args
        self.last_success = None

    def uri(self, path):
        return (
            f"{self.args.s3_uri.rstrip('/')}/"
            f"{Path(self.args.ckpt_dir).name}/{Path(path).name}"
        )

    def transfer(self, source, destination):
        result = subprocess.run(
            ["aws", "s3", "cp", "--only-show-errors", str(source), str(destination)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode:
            raise RuntimeError(f"S3 transfer failed: {result.stderr.strip()}")

    def pull(self, path):
        if Path(path).exists():
            # 🟡 Local state intentionally takes precedence; it may be newer than S3.
            return
        if not self.args.s3_uri:
            raise FileNotFoundError(path)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".download.", dir=destination.parent)
        os.close(fd)
        try:
            if destination.name == "ckpt_latest.pt":
                with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
                    pointer_path = Path(directory) / "pointer.json"
                    self.transfer(self.uri("latest.json"), pointer_path)
                    pointer = json.loads(pointer_path.read_text())
                name = pointer["checkpoint"]
                if Path(name).name != name or not name.startswith("snapshot_"):
                    raise ValueError("invalid remote checkpoint name")
                self.transfer(self.uri(name), temporary)
                if sha256_file(temporary) != pointer["sha256"]:
                    raise ValueError("remote checkpoint hash mismatch")
            else:
                self.transfer(self.uri(path), temporary)
            with open(temporary, "rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            fsync_directory(destination.parent)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def sync(self, checkpoint_path, result_path, force=False):
        if not self.args.s3_uri:
            return
        now = time.monotonic()
        if not force and self.last_success is not None and now - self.last_success < self.args.s3_secs:
            return
        try:
            digest = sha256_file(checkpoint_path)
            name = f"snapshot_{digest}.pt"
            self.transfer(checkpoint_path, self.uri(name))
            with tempfile.TemporaryDirectory() as directory:
                pointer_path = Path(directory) / "latest.json"
                atomic_json(pointer_path, {
                    "schema": SCHEMA, "checkpoint": name, "sha256": digest,
                    "committed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                })
                self.transfer(pointer_path, self.uri("latest.json"))
            self.last_success = time.monotonic()
            print(f"  [s3] committed {name}", flush=True)
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"  [s3] CHECKPOINT COMMIT FAILED: {error}", flush=True)
            if force:
                raise
            return
        try:
            self.transfer(result_path, self.uri(result_path))
        except (OSError, subprocess.SubprocessError, RuntimeError) as error:
            print(f"  [s3] result mirror failed; checkpoint remains authoritative: {error}",
                  flush=True)
        # 🟡 Periodic mirroring is neither zero-loss nor a distributed ownership lock.


def run(family, argv=None):
    args = normalize_args(parser(family).parse_args(argv), family)
    device = torch.device(args.dev)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 AMP requested on unsupported hardware")
    if args.fused and device.type != "cuda":
        raise ValueError("use --no-fused for CPU reference tests")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    meta, data, hashes, manifest = load_data(args.data, args.limit)
    model = Model(args, meta["vocab"], meta["max_L"] + 2).to(device)
    opt, group_names = optimizer_for(model, args)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda epoch: min((epoch + 1) / args.warmup, 1.0)
    )
    generator = torch.Generator().manual_seed(args.seed)
    launch, sources = effective_config(args), source_manifest(family)
    environment = execution_environment(device)
    remote = Remote(args)
    hist, completed, grok, cohort = [], 0, None, COHORT
    warm_start = None
    segments = []
    parent_sha256 = None
    run_id = uuid.uuid4().hex
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        if any(ckpt_dir.glob("ckpt_*.pt")) or Path(args.out).exists():
            raise FileExistsError("fresh run would overwrite existing run artifacts")
        if any(ckpt_dir.glob("control.json*")):
            raise FileExistsError("fresh run has pre-existing control artifacts")
        if args.warm_from:
            warm_start = warm_start_from(
                args.warm_from, model, launch, hashes, sources,
                args.warm_parent_sha256, args.warm_legacy_schema,
            )
            print("warm start: " + json.dumps(warm_start, sort_keys=True), flush=True)
    else:
        remote.pull(args.resume)
        ck, parent_sha256 = load_checkpoint_snapshot(args.resume)
        completed, hist, grok, cohort = restore_checkpoint(
            ck, model, opt, sched, generator, args, launch, hashes, sources, group_names
        )
        segments = list(ck["execution_segments"])
        run_id = ck["run_id"]
        previous_environment = segments[-1]["environment"]
        if previous_environment != environment:
            if not args.allow_environment_change:
                raise ValueError(
                    "execution environment changed; inspect provenance and explicitly "
                    "declare --allow_environment_change for a migration trajectory"
                )
            cohort = "environment-migration"
        warm_start = ck.get("warm_start")
        print(f"resumed from {args.resume} at {completed:,} completed updates", flush=True)

    segments.append({
        "segment_id": uuid.uuid4().hex,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hostname": platform.node(),
        "instance_id": os.environ.get("CAMPAIGN_INSTANCE_ID"),
        "availability_zone": os.environ.get("CAMPAIGN_AVAILABILITY_ZONE"),
        "ami_id": os.environ.get("CAMPAIGN_AMI_ID"),
        "start_completed_updates": completed,
        "parent_checkpoint_sha256": parent_sha256,
        "environment": environment,
        "environment_change_declared": args.allow_environment_change,
        "resume_path": args.resume or None,
        "warm_from_sha256": (warm_start or {}).get("parent_sha256"),
        "seconds_in_process": 0.0,
    })
    # 🟡 These paths describe the segment's invocation, not a replacement parent record.
    # The authoritative warm_start record is never rebuilt on resume.

    non_emb = sum(value.numel() for value in model.parameters()) - model.emb.weight.numel()
    if args.pos == "learned":
        non_emb -= model.pos.weight.numel()
    print(f"train {len(data['train'][0]):,} | test {len(data['test'][0]):,} | "
          f"vocab {meta['vocab']} | seq {meta['max_L'] + 2}", flush=True)
    print(f"arm: layers={args.layers} loops={args.loops} depth={args.layers * args.loops} "
          f"init_depth={model.init_depth} pos={args.pos} non-emb params {non_emb:,}", flush=True)
    print("cfg: " + json.dumps(vars(args), sort_keys=True), flush=True)
    if args.experts > 1:
        from moe_block import aux_bounds, sink_reference
        print(f"MoE: dispatch={args.dispatch} conservative aux enclosure="
              f"{aux_bounds(args.experts, args.topk)}; sink construction reference="
              f"{sink_reference(args.experts, args.topk):.6g}", flush=True)

    # 🟡 fullgraph checks Dynamo tracing, not successful CUDA graph capture, memory
    # fit, numerical parity, or training quality. Those require execution.
    if args.compile and args.compile_scope == "block":
        # 🟡 One Dynamo artifact should serve every Block instance, since parameters are
        # traced as inputs; a recompile per block would exhaust the cache and fall back
        # to eager SILENTLY. The GPU gate reads torch._dynamo.utils.counters["stats"]["unique_graphs"]
        # before any timing from this path is believed.
        model.compiled_layers = [
            torch.compile(block, mode=args.compile_mode, fullgraph=True)
            for block in model.layers
        ]
        train_forward = model
    elif args.compile:
        train_forward = torch.compile(model, mode=args.compile_mode, fullgraph=True)
    else:
        train_forward = model
    amp_context = (
        (lambda: torch.autocast(device.type, dtype=torch.bfloat16))
        if args.amp else nullcontext
    )

    Xcpu, Ycpu, Lcpu = data["train"]
    Xtrain, Ytrain = Xcpu.to(device), Ycpu.to(device)
    start_time = time.monotonic()
    gate = max(5 * launch["warmup"], math.ceil(0.20 * launch["steps"]))
    bench_start = None
    model.train()

    def result_payload():
        segments[-1]["seconds_in_process"] = time.monotonic() - start_time
        return {
            "schema": SCHEMA,
            "run_id": run_id,
            "args": vars(args).copy(),
            "launch_config": launch,
            "dataset_hashes": hashes,
            "source_hashes": sources,
            "item_manifest": manifest,
            "execution_segments": segments,
            "cohort": cohort,
            "warm_start": warm_start,
            "scientific_identity": scientific_identity(warm_start),
            "non_emb": non_emb,
            "total_params": sum(p.numel() for p in model.parameters()),
            "grok_step": grok,
            "hist": hist,
            "completed_updates": completed,
            "complete": completed == args.steps and not args.stop_requested,
            "registered_endpoint_complete": (
                completed == launch["steps"]
                and not args.stop_requested
                and not any("control_change" in row for row in hist)
            ),
            "stopped": args.stop_requested,
            "final_L_star": final_Lstar(hist),
        }

    def save(tag, mirror=False, force_remote=False):
        payload = result_payload()
        checkpoint = dict(payload)
        checkpoint.update({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "optimizer_group_names": group_names,
            "gen": generator.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "python_rng": random.getstate(),
            "step": completed,
            "runtime": {
                "lr": args.lr, "steps": args.steps, "stop_requested": args.stop_requested,
            },
        })
        path = ckpt_dir / f"ckpt_{tag}.pt"
        atomic_write(path, lambda stream: torch.save(checkpoint, stream))
        atomic_json(args.out, payload)
        if mirror:
            remote.sync(path, args.out, force=force_remote or tag == "final")
        return path

    if completed > args.steps:
        raise ValueError("checkpoint is past the requested runtime endpoint")
    if args.fresh and not args.bench:
        # 🟢 This artifact allows an EXACT initial-state test; there is no need to
        # infer loading from a loose post-update distance threshold.
        save("initial")
        save("latest", mirror=True, force_remote=True)

    while completed < args.steps and not args.stop_requested:
        step = completed + 1
        ix_cpu = torch.randint(len(Xcpu), (args.batch,), generator=generator)
        ix = ix_cpu.to(device)
        xb = Xtrain[ix]
        if args.bucket:
            # 🟢 Trailing PAD cannot influence EQ under causal dense attention.
            xb = xb[:, :int(Lcpu[ix_cpu].max()) + 1]
        if args.compile:
            torch.compiler.cudagraph_mark_step_begin()
        opt.zero_grad(set_to_none=True)
        with amp_context():
            logits, aux, z, diagnostics = train_forward(xb)
            answer = logits[torch.arange(args.batch, device=device), Lcpu[ix_cpu].to(device)]
            ce = F.cross_entropy(answer, Ytrain[ix])
            loss = ce + args.aux_alpha * aux + args.z_beta * z
        should_evaluate = (
            step % args.every == 0 or step == args.steps or step == args.interrupt_after
        )
        snapshot = None
        if should_evaluate:
            # 🟢 Training statistics precede the update; held-out statistics follow it.
            snapshot = {
                "loss": float(loss.detach()),
                "ce": float(ce.detach()),
                "aux": float(aux.detach()),
                "z": float(z.detach()),
                "ok": answer.detach().argmax(-1).eq(Ytrain[ix]).cpu(),
                "optimizer_lrs_used": [group["lr"] for group in opt.param_groups],
                "train_metrics_completed_updates": completed,
            }
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.clip, error_if_nonfinite=True
        )
        opt.step()
        sched.step()
        completed = step
        del logits, answer, loss, ce, aux, z, diagnostics

        if args.bench:
            if device.type == "cuda":
                torch.cuda.synchronize()
            if completed == args.bench_skip:
                bench_start = time.monotonic()
                # 🟢 The skipped interval holds compile and CUDA-graph capture; record it
                # so the depth-1024 gate can read compile cost instead of inferring it.
                print(f"BENCH warmup {completed} steps in {time.monotonic() - start_time:.1f} s "
                      f"(includes compile and capture)", flush=True)
            if completed == args.bench:
                measured = completed - args.bench_skip
                elapsed = time.monotonic() - bench_start
                peak = (torch.cuda.max_memory_allocated(device) / 2 ** 30
                        if device.type == "cuda" else float("nan"))
                print(f"BENCH {1000 * elapsed / measured:.3f} ms/step "
                      f"over {measured} post-warmup intervals | peak {peak:.2f} GB",
                      flush=True)
                if args.compile:
                    # 🔴 --compile_scope block is only a win if ONE artifact served every
                    # Block; a recompile per instance falls back to eager without an error.
                    from torch._dynamo.utils import counters
                    print(f"BENCH dynamo unique_graphs={counters['stats'].get('unique_graphs')} "
                          f"aot_total={counters['aot_autograd'].get('total')} "
                          f"graph_breaks={sum(counters['graph_break'].values())}", flush=True)
                return 0
            continue

        if should_evaluate:
            acc, bits, router = evaluate(
                model, data["test"], manifest, amp_context, device,
                args.experts, args.topk, step, gate,
            )
            lstar = contiguous_Lstar(acc, levels=LADDER)
            batch_levels = Lcpu[ix_cpu]
            ok = snapshot.pop("ok")
            per_level = {
                level: float(ok[batch_levels == level].float().mean())
                if bool((batch_levels == level).any()) else None
                for level in LADDER
            }
            row = {
                "step": step, **snapshot, "train_acc": float(ok.float().mean()),
                "train_acc_by_L": per_level, "acc": acc, "L_star": lstar,
                "grad_norm": float(grad_norm), "item_bits": bits,
                "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 2 ** 30
                                if device.type == "cuda" else None),
                "item_mapping_sha256": manifest["mapping_sha256"],
                "router": router, "sec_since_resume": time.monotonic() - start_time,
                "segment_id": segments[-1]["segment_id"],
            }
            hist.append(row)
            if grok is None and lstar > 0:
                # 🟡 First observed prefix crossing is not, by itself, classical grokking.
                grok = step
            columns = " ".join(f"L{level} {acc[level]:.3f}" for level in LADDER)
            print(f"{step:8d} loss {row['loss']:.4f} ce {row['ce']:.4f} "
                  f"tr {row['train_acc']:.3f} | {columns} | L*={lstar}", flush=True)
            if router["flags"]:
                print(f"  router diagnostics: {router['flags']} (no automatic exclusion)",
                      flush=True)

            receipt = apply_control(
                ckpt_dir / "control.json", step, opt, sched, args, hist
            )
            save(
                "latest", mirror=True,
                force_remote=receipt is not None or step == args.interrupt_after,
            )
            consume_control(receipt, step)
            if step % args.ckpt_every == 0:
                save(str(step))
            if step == args.interrupt_after:
                return 75

    last_eval_step = next(
        (row["step"] for row in reversed(hist) if "L_star" in row), None
    )
    if last_eval_step != completed:
        acc, bits, router = evaluate(
            model, data["test"], manifest, amp_context, device,
            args.experts, args.topk, completed, gate,
        )
        lstar = contiguous_Lstar(acc, levels=LADDER)
        hist.append({
            "step": completed, "acc": acc, "L_star": lstar,
            "item_bits": bits, "item_mapping_sha256": manifest["mapping_sha256"],
            "router": router, "evaluation_only": True,
            "segment_id": segments[-1]["segment_id"],
        })
        if grok is None and lstar > 0:
            grok = completed
    save("latest")
    final_path = save("final", mirror=True, force_remote=True)
    print(f"DONE. completed_updates={completed} complete="
          f"{completed == args.steps and not args.stop_requested} "
          f"final L*={final_Lstar(hist)} model={final_path}", flush=True)
    return 0
