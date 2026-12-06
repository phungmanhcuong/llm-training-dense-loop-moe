import argparse
from dataclasses import dataclass
import fcntl
import json
import math
from pathlib import Path
import uuid

from durable_io import atomic_json, durable_rename


@dataclass(frozen=True)
class ControlReceipt:
    request_id: str
    pending_path: str
    stop: bool


def write_control(path, payload):
    # 🔴 Shell redirection exposes partial JSON and can modify an inode after a reader
    #    has opened it. All campaign writers must use this atomic publisher.
    #    The lock serializes cooperating publishers; an occupied mailbox is not overwritten.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            raise FileExistsError(f"unclaimed request already exists: {path}")
        request_id = uuid.uuid4().hex
        atomic_json(path, {"request_id": request_id, "payload": payload})
    return request_id


def read_control(path):
    # 🟡 Parse failure is not permission to delete a request as "applied".
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("control must be an object")
    return value


def _validate(payload, step):
    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload must be a nonempty object")
    unknown = set(payload) - {"lr", "max_steps", "stop"}
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    result = {}
    if "lr" in payload:
        value = payload["lr"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("lr must be a number, not a string or boolean")
        if not math.isfinite(value) or not 0 < value <= 1e-2:
            raise ValueError("lr must be finite and in (0, 1e-2]")
        result["lr"] = float(value)
    if "max_steps" in payload:
        value = payload["max_steps"]
        # 🔴 int(1000.9) and int(True) silently accepted different commands.
        if type(value) is not int or value <= step:
            raise ValueError("max_steps must be an integer greater than the completed step")
        result["max_steps"] = value
    if "stop" in payload:
        # 🔴 bool("false") is True and previously stopped a run.
        if type(payload["stop"]) is not bool:
            raise ValueError("stop must be a JSON boolean")
        result["stop"] = payload["stop"]
    return result


def apply_control(path, step, opt, sched, args, hist, log=print):
    # 🔴 Claim first, then parse the immutable claimed file. Retirement never touches
    #    control.json, so a request arriving after this poll survives.
    #    A crash after claiming is recoverable: pending files are polled before new mail.
    #    This protocol assumes ONE trainer per checkpoint directory and atomic publishers.
    path = Path(path)
    while True:
        pending = sorted(path.parent.glob(path.name + ".pending.*"))
        if pending:
            claimed = pending[0]
        else:
            claimed = path.with_name(path.name + ".pending." + uuid.uuid4().hex)
            try:
                durable_rename(path, claimed)
            except FileNotFoundError:
                return None

        # 🟢 The claim ID, rather than payload equality, identifies a delivery. Identical
        #    commands published twice are two requests; replaying one claim is not.
        claim_id = claimed.name.rsplit(".pending.", 1)[1]
        previous = next(
            (row for row in hist if row.get("control_request_id") == claim_id), None
        )
        if previous is None:
            break
        # A claim already in the history was applied and saved, but the run stopped before
        # retiring it. Retire it under the step it was applied at, then read the mailbox
        # again, so a request published in the meantime is not skipped.
        consume_control(ControlReceipt(claim_id, str(claimed), previous["control_stop"]),
                        previous["step"])

    try:
        envelope = read_control(claimed)
        payload = envelope.get("payload", envelope)
        command = _validate(payload, step)
    except (OSError, ValueError, TypeError) as error:
        # 🔴 Rejected requests are preserved as rejected, not falsely acknowledged as
        #    applied. A malformed mailbox no longer blocks later valid requests.
        # Rename the file only: a folder name that contains ".pending." must stay as it is.
        rejected = claimed.with_name(claimed.name.replace(".pending.", ".rejected.", 1))
        durable_rename(claimed, rejected)
        log(f"  [control] REJECTED {rejected}: {error}", flush=True)
        return None

    changes = {}
    if "lr" in command:
        new = command["lr"]
        old = args.lr
        # 🔴 Changing base_lrs alone leaves the next optimizer update at the old rate:
        #    LambdaLR is advanced AFTER opt.step(). Update the current scheduled rates now,
        #    without advancing scheduler time.
        if not hasattr(sched, "lr_lambdas"):
            raise TypeError("live LR changes require LambdaLR")
        if len(sched.lr_lambdas) != len(opt.param_groups):
            raise ValueError("scheduler/optimizer group mismatch")
        sched.base_lrs = [new] * len(opt.param_groups)
        current = []
        for group, multiplier in zip(opt.param_groups, sched.lr_lambdas):
            group["initial_lr"] = new
            group["lr"] = new * multiplier(sched.last_epoch)
            current.append(group["lr"])
        sched._last_lr = current
        args.lr = new
        changes["lr"] = {"from": old, "to": new}

    if "max_steps" in command:
        changes["max_steps"] = {"from": args.steps, "to": command["max_steps"]}
        args.steps = command["max_steps"]

    stop = command.get("stop", False)
    if stop:
        changes["stop"] = True
        args.stop_requested = True

    # 🟢 Even an accepted no-op needs a receipt. Otherwise it remains pending forever.
    hist.append({
        "step": step,
        "control_request_id": claim_id,
        "publisher_request_id": envelope.get("request_id"),
        "control_payload": command,
        "control_change": changes,
        "control_stop": stop,
    })
    log(f"  [control] step {step}: {json.dumps(changes)}", flush=True)
    return ControlReceipt(claim_id, str(claimed), stop)


def consume_control(receipt, step):
    # 🔴 The old API accepted only a mailbox path and retired whatever occupied it.
    #    Require the exact claim returned by apply_control, after the authoritative
    #    checkpoint containing its history and runtime settings has been fsynced.
    # 🟡 The caller owns that persistence ordering; a receipt alone cannot prove a save.
    if receipt is None:
        return
    if not isinstance(receipt, ControlReceipt):
        raise TypeError("consume_control requires a ControlReceipt")
    source = Path(receipt.pending_path)
    expected_suffix = ".pending." + receipt.request_id
    if not source.name.endswith(expected_suffix):
        raise ValueError("receipt/path mismatch")
    destination = source.with_name(source.name.replace(
        expected_suffix, f".applied_{step}.{receipt.request_id}"
    ))
    try:
        durable_rename(source, destination)
    except FileNotFoundError:
        # 🟢 Retirement is idempotent, but a missing source without its receipt archive
        #    is not silently treated as success.
        if not Path(destination).exists():
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("json_payload")
    cli = parser.parse_args()
    print(write_control(cli.path, json.loads(cli.json_payload)))
