"""Shared plotting setup for the demos, and the import path for drifting.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))           # so the demos can `import drifting` from the repo root
FIGURES = ROOT / "demos" / "figures"

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#c8c8c8"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
DATASET_COLOR = {"bimodal": BLUE, "ring": ORANGE, "swissroll": GREEN}
DATASET_NAME = {"bimodal": "bimodal", "ring": "8-Gaussian ring", "swissroll": "swiss roll"}

# cyclic map (for an angle) whose colors all stay visible on white
CYCLIC = LinearSegmentedColormap.from_list(
    "cyc", ["#257de0", "#6a4ce2", "#ee7fac", "#ec4647", "#f2a600", "#00b894", "#257de0"])
# diverging map for signed quantities (curl): blue < 0 < red, light gray at 0
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42b2c"])

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRAY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "legend.frameon": False, "figure.dpi": 100})


def plane(ax, lim=None):
    """Square axes for a 2D point cloud."""
    ax.set_aspect("equal")
    if lim is not None:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"wrote {path.relative_to(ROOT)}")
