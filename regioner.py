import warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

warnings.filterwarnings("ignore")
THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 65.0
REGIONER = [
    ("Small Box", (-25, -15, -40, -30), "white"),
    ("Large Box", (-100, 100, -63, 0), "black"),
    ("Seabed Box", (-100, 100, -72, -63), "magenta"),
    ("Below Seabed Box", (-100, 100, -80, -72), "orange"),
    ("Plume Box", (0, 10, -60, -40), "red"),
    ("Reference Box", (20, 30, -50, -30), "black"),
]

W = np.load(DATA_DIR / "cube.npy", mmap_mode="r")[:, :, 305 - 200]
X = np.load(DATA_DIR / "X.npy"); Z = np.load(DATA_DIR / "Z.npy")
v = W[np.isfinite(W)]

cmap = plt.get_cmap("jet").copy()
cmap.set_bad(cmap(0.0))

fig, ax = plt.subplots(figsize=(16, 8.5))
ax.pcolormesh(X, Z, np.ma.masked_invalid(W), shading="nearest", cmap=cmap, vmin=np.percentile(v, 2),
              vmax=np.percentile(v, 98))
for navn, (x0, x1, z0, z1), farge in REGIONER:
    ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fill=False, edgecolor=farge, lw=3,
                           ls="--" if navn == "Large Box" else "-", label=navn))
th = np.radians(np.linspace(THETA_MIN, THETA_MAX, 200))
ax.plot(np.r_[0, R_MAX * np.sin(th), 0], np.r_[0, -R_MAX * np.cos(th), 0], color="lime", lw=3,
        label="Detection Area")
ax.set_xlim(-130, 130); ax.set_ylim(-82, 2); ax.set_aspect("equal")
ax.set_xlabel("x (m)", fontsize=16); ax.set_ylabel("z (m)", fontsize=16)
ax.tick_params(labelsize=14)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, fontsize=15, facecolor="0.7")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_regioner_ping305.png", dpi=200, bbox_inches="tight")
