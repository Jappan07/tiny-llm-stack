"""Training text: the source code of Python's own standard library.

It is already on any machine that can run this, so nothing is downloaded.
"""

import hashlib
import sysconfig
from pathlib import Path

# Tests, generated tables and bundled packages are not useful to learn from.
SKIP = {"test", "tests", "site-packages", "encodings", "pydoc_data", "ensurepip",
        "idlelib", "turtledemo", "__pycache__", "_vendor"}


def load_files(limit=None):
    root = Path(sysconfig.get_paths()["stdlib"])
    train, held_out = [], []
    paths = sorted(p for p in root.rglob("*.py") if not SKIP & set(p.relative_to(root).parts))
    for path in paths[:limit]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue
        # Split by whole file, on a hash of the name, so that the model is
        # tested on files it never saw and the split never changes.
        name = path.relative_to(root).as_posix()
        bucket = hashlib.sha256(name.encode()).digest()[0] % 10
        (held_out if bucket == 0 else train).append(text)
    return train, held_out
