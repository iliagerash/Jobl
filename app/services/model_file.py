"""Model files whose big arrays are shared by all API processes.

The file is a pickle, with the arrays' bytes stored after it. Loading maps them from the file instead of copying them,
so the 4 processes of the API use the same memory. Older plain pickles can be read too.
"""

import mmap
import os
import pickle
from pathlib import Path
from typing import Any

_ALIGN = 64


def _padded(size: int) -> int:
    return -(-size // _ALIGN) * _ALIGN


def save_model(path: str | Path, artifact: Any) -> None:
    """Writes a new file and renames it: a running API may still have the old one mapped, which must never change."""
    buffers: list[pickle.PickleBuffer] = []
    body = pickle.dumps(artifact, protocol=5, buffer_callback=buffers.append)
    raw = [b.raw() for b in buffers]
    head = pickle.dumps({"shared_arrays": [len(r) for r in raw], "body": len(body)})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".tmp")
    with open(new, "wb") as f:
        f.write(head)
        f.write(body)
        for r in raw:
            f.write(b"\0" * (_padded(f.tell()) - f.tell()))
            f.write(r)
    os.replace(new, path)


def load_model(path: str | Path) -> Any:
    """The arrays are read-only."""
    with open(path, "rb") as f:
        head = pickle.load(f)
        if not (isinstance(head, dict) and "shared_arrays" in head):
            return head
        body = f.read(head["body"])
        at = f.tell()
        view = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
    buffers = []
    for size in head["shared_arrays"]:
        at = _padded(at)
        buffers.append(view[at : at + size])
        at += size
    return pickle.loads(body, buffers=buffers)
