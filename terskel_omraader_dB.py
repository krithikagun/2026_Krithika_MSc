import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"
PING0   = 200
K       = 10
N_SIGMA = 3
PINGS_UTEN = list(range(270, 282))

OMRAADER = [
    ("Water column",      (-25, -15, -40, -30), "steelblue"),
    ("Seabed",            (-100, 100, -72, -63), "saddlebrown"),
    ("Below the seabed",  (-100, 100, -80, -72), "seagreen"),
]

cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")

resultat = []
for navn, (x0, x1, z0, z1), farge in OMRAADER:
    m = (X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)
    data = cube[m]                   
    raa, res = [], []
    for p in PINGS_UTEN:
        i = p - PING0
        bg = np.nanmedian(data[:, i - K:i], axis=1)
        raa.append(data[:, i])
        res.append(data[:, i] - bg)
    raa = np.concatenate(raa); raa = raa[np.isfinite(raa)]
    res = np.concatenate(res); res = res[np.isfinite(res)]
    resultat.append((navn, farge, raa, res))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, idx, tittel, xlabel in [
        (axes[0], 2, "(a) Raw echo strength", "Echo strength (dB)"),
        (axes[1], 3, "(b) Residual", "Residual (dB)")]:
    alle = np.concatenate([r[idx] for r in resultat])
    bins = np.arange(np.floor(alle.min()) - 0.125, np.ceil(alle.max()) + 0.5, 0.5)
    for navn, farge, *data in resultat:
        v = data[idx - 2]
        mu, sig = float(np.mean(v)), float(np.std(v))
        T = mu + N_SIGMA * sig
        ax.hist(v, bins=bins, alpha=0.45, color=farge, density=True,
                label=navn)
        ax.axvline(T, color=farge, lw=2, ls="--")
        print(f"{navn}, {'rå' if idx == 2 else 'residual'}: μ={mu:.1f}, σ={sig:.1f}, μ+3σ={T:.1f}")
    ax.plot([], [], color="gray", lw=2, ls="--", label=f"μ+{N_SIGMA}σ")
    ax.set_title(tittel)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(DATA_DIR / "fig_terskel_omraader.png", dpi=150, bbox_inches="tight")
