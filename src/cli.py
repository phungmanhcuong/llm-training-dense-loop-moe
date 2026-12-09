"""Command-line settings of the trainer: the flags and the checks on their values."""
import argparse
import math
from pathlib import Path

from provenance import valid_sha256


def parser(family):
    p = argparse.ArgumentParser()
    for name, default in (
        ("layers", 8), ("loops", 1), ("d", 256), ("dff", 1024), ("heads", 4),
        ("steps", 30000), ("batch", 32), ("warmup", 1000), ("every", 2000),
        ("seed", 1337), ("limit", 0), ("ckpt_every", 10000), ("s3_secs", 1200),
        ("bench", 0), ("bench_skip", 0),
    ):
        p.add_argument("--" + name, type=int, default=default)
    for name, default in (("lr", 3e-4), ("wd", 0.1), ("clip", 5.0)):
        p.add_argument("--" + name, type=float, default=default)
    for name, default in (
        ("data", "dataset_ladder_v2"), ("out", "result.json"),
        ("dev", "cuda"), ("ckpt_dir", "ckpt"), ("s3_uri", ""), ("resume", ""),
        ("compile_mode", "reduce-overhead"),
    ):
        p.add_argument("--" + name, default=default)
    for name in ("amp", "compile", "fused", "bucket"):
        p.add_argument("--" + name, action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--pos", choices=("learned", "rope"), default="learned")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--legacy_resume", action="store_true")

    # 🟢 A warm start loads weights into a NEW trajectory. The parent's optimizer,
    # scheduler, RNG, completed-update count, and metric history are not restored.
    p.add_argument("--warm_from", default="")
    # 🔴 A pathname is not an expected identity. The launcher must pass the gate's
    # digest through to the actual loader, including on parentless spot recovery.
    p.add_argument("--warm_parent_sha256", default="")
    # 🟡 Accept a parent written by an EARLIER schema, with the skew RECORDED, not hidden.
    # Arm D and every checkpoint predating the 2026-09-12 release is schema 2: it has no
    # "registered_endpoint_complete" key, and its step counter is one ahead of its
    # launch_config["steps"] (50001 vs 50000). Those are known, named differences in the
    # writer, not evidence about the run. Nothing else is relaxed: dataset hashes, tensor
    # keys, dtypes, completion and not-stopped are all still enforced.
    p.add_argument("--warm_legacy_schema", action="store_true")
    p.add_argument("--allow_environment_change", action="store_true")
    p.add_argument("--interrupt_after", type=int, default=0)
    # 🟡 Zero disables the interruption hook; it does NOT request a step-zero exit.
    # The initial checkpoint, written before any update, is the step-zero artifact.
    # 🟢 Depth-1024 arms (2026-09-18). Both default OFF, so every existing launch line is
    # unchanged; both enter launch_config because they change the executed graph.
    #   --act_ckpt       recompute each block application during backward instead of
    #                    storing its activations: memory O(1) in depth, ~one extra forward.
    #   --compile_scope  model = one unrolled graph of layers*loops applications (today's
    #                    path); block = compile each Block once and keep the Python loop,
    #                    so compile time and inductor host memory stop growing with depth.
    p.add_argument("--act_ckpt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--compile_scope", choices=("model", "block"), default="model")
    if family == "loop":
        p.add_argument("--loop_norm", choices=("inside", "end"), default="inside")
        # 🟡 Default True keeps the declared Loop treatment (every parameter decays).
        # wd 1.0 at lr 7.6e-5 shrinks any parameter the gradient does not hold by
        # exp(-lr*wd*steps) = exp(-3.8) over 50,000 steps; with all-parameter decay the
        # MoE run measured LayerNorm gains of 0.003-0.012 (2026-09-06). --no-decay_norms
        # applies the MoE grouping instead: >=2-D weights decay, 1-D parameters do not.
        p.add_argument("--decay_norms", action=argparse.BooleanOptionalAction, default=True)
        p.add_argument("--init_depth", type=int, default=0)
        p.add_argument("--damp", action="store_true")
        p.add_argument("--damp_compensate", action="store_true")
        p.add_argument("--cot", action="store_true")
    else:
        p.add_argument("--experts", type=int, default=1)
        p.add_argument("--topk", type=int, default=2)
        p.add_argument("--moe_every", type=int, default=2)
        p.add_argument("--moe_offset", type=int, default=0)
        p.add_argument("--aux_alpha", type=float, default=0.01)
        p.add_argument("--z_beta", type=float, default=0.001)
        p.add_argument("--dispatch", choices=("static", "sparse_eager"), default="static")
    return p


def _apply_family_defaults(args, family):
    args.family = family
    defaults = {
        "experts": 1, "topk": 2, "moe_every": 2, "moe_offset": 0,
        "aux_alpha": 0.0, "z_beta": 0.0, "dispatch": "static",
        "loop_norm": "inside", "init_depth": 0, "damp": False,
        "damp_compensate": False, "cot": False,
        "act_ckpt": False, "compile_scope": "model",
        # The MoE optimizer never decays 1-D weights or routers, so record that, not the opposite.
        "decay_norms": family == "loop",
    }
    for name, value in defaults.items():
        if not hasattr(args, name):
            setattr(args, name, value)


def _check_shape(args):
    for name in ("layers", "loops", "d", "dff", "heads", "steps", "batch",
                 "warmup", "every", "ckpt_every", "s3_secs"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.d % args.heads or (args.pos == "rope" and (args.d // args.heads) % 2):
        raise ValueError("head dimension must divide d and be even for RoPE")


def _check_experts(args):
    if args.experts < 1 or args.moe_every < 1:
        raise ValueError("invalid expert/block configuration")
    if args.experts > 1 and not 1 <= args.topk <= args.experts:
        raise ValueError("require 1 <= topk <= experts")
    if args.experts > 1 and not any(
        (index + 1 + args.moe_offset) % args.moe_every == 0
        for index in range(args.layers)
    ):
        raise ValueError("configuration contains no MoE blocks")
    if args.compile and args.experts > 1 and args.dispatch == "sparse_eager":
        raise ValueError("sparse_eager requires --no-compile")
    if args.act_ckpt and args.experts > 1:
        # 🔴 MoEFFN publishes aux/z through block.moe.last as a forward side effect; a
        # recomputed forward would publish them again inside backward. Dense only.
        raise ValueError("--act_ckpt supports dense blocks only")


def _check_treatment(args):
    if args.damp_compensate and not args.damp:
        raise ValueError("--damp_compensate requires --damp")
    if args.init_depth < 0 or args.limit < 0:
        raise ValueError("negative init_depth or limit")
    if min(args.bench, args.bench_skip, args.interrupt_after) < 0:
        raise ValueError("negative benchmark or interruption setting")
    for name in ("aux_alpha", "z_beta"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if args.cot:
        raise ValueError("--cot requires a separately specified chain dataset and objective")


def _check_optimizer(args):
    if not 0 < args.lr <= 1e-2 or not math.isfinite(args.lr):
        raise ValueError("invalid lr")
    if not math.isfinite(args.wd) or args.wd < 0 or not math.isfinite(args.clip) or args.clip <= 0:
        raise ValueError("invalid wd or clip")


def _check_run_mode(args):
    if args.bench and not 1 <= args.bench_skip < args.bench <= args.steps:
        raise ValueError("require 1 <= bench_skip < bench <= steps")
    if not args.bench and args.bench_skip:
        raise ValueError("--bench_skip requires --bench")
    if args.fresh == bool(args.resume):
        raise ValueError("specify exactly one of --fresh and --resume")


def _check_warm_start(args):
    if args.warm_parent_sha256 and not valid_sha256(args.warm_parent_sha256):
        raise ValueError("--warm_parent_sha256 must be a lowercase SHA256 digest")
    if args.warm_parent_sha256 and not args.warm_from:
        raise ValueError("--warm_parent_sha256 requires --warm_from")
    # 🔴 The unconditional existence check made parentless recovery unreachable,
    # despite restore_checkpoint's supposed absent-parent branch.
    if args.fresh and args.warm_from and not Path(args.warm_from).is_file():
        raise ValueError(f"--warm_from parent not found: {args.warm_from}")
    parent_absent = bool(args.resume and args.warm_from) and not Path(args.warm_from).exists()
    if parent_absent and not args.warm_parent_sha256:
        raise ValueError("absent warm parent on resume requires --warm_parent_sha256")
    if args.legacy_resume:
        raise ValueError(
            "legacy migration is not implemented safely; use original code or an audited transform"
        )


def normalize_args(args, family):
    """Fills the settings the other family owns, then rejects values the trainer cannot run.

    The checks run in a fixed order, so a command line with several faults always reports
    the same one.
    """
    _apply_family_defaults(args, family)
    _check_shape(args)
    _check_experts(args)
    _check_treatment(args)
    _check_optimizer(args)
    _check_run_mode(args)
    _check_warm_start(args)
    args.stop_requested = False
    return args
