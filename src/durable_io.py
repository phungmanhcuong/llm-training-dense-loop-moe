import contextlib
import json
import os
from pathlib import Path
import tempfile


def fsync_directory(path):
    # 🟡 Directory fsync makes a rename durable on the campaign's local Linux filesystem.
    #    It does not make the root volume survive instance reclamation.
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, writer):
    # 🔴 Writing ckpt_latest.pt or results JSON in place can destroy the last usable
    #    checkpoint on interruption. Flush a same-filesystem temporary file, replace,
    #    and fsync the parent directory instead.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def atomic_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data))


def durable_rename(source, destination):
    source, destination = Path(source), Path(destination)
    os.replace(source, destination)
    fsync_directory(destination.parent)
    if source.parent != destination.parent:
        fsync_directory(source.parent)
