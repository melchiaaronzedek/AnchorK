"""Input / output locations of the figure scripts: results under $ANCHORK_RESULTS (default <repo>/results), figures
written to $ANCHORK_FIGURES (default <repo>/figures/out), data under $ANCHORK_DATA (default <repo>/data)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("ANCHORK_RESULTS", REPO / "results"))
DATA = Path(os.environ.get("ANCHORK_DATA", REPO / "data"))
OUT = Path(os.environ.get("ANCHORK_FIGURES", REPO / "figures" / "out"))
OUT.mkdir(parents=True, exist_ok=True)
