"""Ensure the local repository's python/ package takes precedence over any global install."""
import pathlib
import sys

_LOCAL_PYTHON = str(pathlib.Path(__file__).resolve().parent.parent / "python")
if sys.path[:1] != [_LOCAL_PYTHON]:
    if _LOCAL_PYTHON in sys.path:
        sys.path.remove(_LOCAL_PYTHON)
    sys.path.insert(0, _LOCAL_PYTHON)
