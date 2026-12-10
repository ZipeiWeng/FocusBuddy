"""Local path handling for private AI-reference experiment artifacts."""
from __future__ import annotations

import os
from pathlib import Path


def local_path(path: str | os.PathLike) -> Path:
    """Return a resolved Path that supports long Windows workspace names.

    Relative paths are resolved against the current working directory. Win32
    extended-length drive/UNC paths avoid a machine-wide registry change. The
    returned Path retains that prefix so later child file writes are also safe.
    """
    absolute = os.path.abspath(os.fspath(Path(path).expanduser()))
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        absolute = ("\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\")
                    else "\\\\?\\" + absolute)
    return Path(absolute).resolve()
