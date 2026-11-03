"""Configurable locations. Every experiment reads these, so no absolute path is hard-coded.

  ANCHORK_DATA     dataset root (default <repo>/data); layout in REPRODUCE.md
  ANCHORK_RESULTS  where result JSON files are written (default <repo>/results)
  ANCHORK_SCRATCH  large temporary arrays: references, neighbour lists (default <repo>/scratch)
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA = os.environ.get("ANCHORK_DATA", os.path.join(REPO, "data"))
RESULTS = os.environ.get("ANCHORK_RESULTS", os.path.join(REPO, "results"))
SCRATCH = os.environ.get("ANCHORK_SCRATCH", os.path.join(REPO, "scratch"))

if REPO not in sys.path:          # `import anchork` from any experiment directory
    sys.path.insert(0, REPO)


def results(*parts):
    p = os.path.join(RESULTS, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def scratch(*parts):
    p = os.path.join(SCRATCH, *parts)
    os.makedirs(p, exist_ok=True)
    return p
