import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"
K       = 10
N_SIGMA = 2
PINGS_UTEN = [p - 200 for p in range(270, 282)]

OMRAADER = [
    ("Small Box",        (-25, -15, -40, -30),  "steelblue"),
    ("Seabed Box",       (-100, 100, -72, -63), "saddlebrown"),
    ("Below Seabed Box", (-100, 100, -80, -72), "seagreen"),
]

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")

# rå ekkostyrke og residual
verdier = []
for navn, (x0, x1, z0, z1), farge in OMRAADER:
    data = cube[(X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)]
    raa = data[:, PINGS_UTEN].T
    res = raa - np.array([np.nanmedian(data[:, i - K:i], axis=1) for i in PINGS_UTEN])
    verdier.append((navn, farge, [raa[np.isfinite(raa)], res[np.isfinite(res)]]))

plt.rcParams.update({"font.size": 14})
fig, axes = plt.subplots(2, 1, figsize=(11, 11))
for j, (ax, tittel, xlabel, typ) in enumerate([
        (axes[0], "(a) Raw echo strength", "Echo strength (dB)", "rå"),
        (axes[1], "(b) Residual", "Residual (dB)", "residual")]):
    alle = np.concatenate([v[j] for _, _, v in verdier])
    bins = np.arange(np.floor(alle.min()) - 0.125, np.ceil(alle.max()) + 0.5, 0.5)
    for navn, farge, v in verdier:
        mu, sig = v[j].mean(), v[j].std()
        ax.hist(v[j], bins=bins, alpha=0.45, color=farge, density=True, label=navn)
        ax.axvline(mu + N_SIGMA * sig, color=farge, lw=2, ls="--")
        print(f"{navn}, {typ}: mu={mu:.1f}, std={sig:.1f}, mu+{N_SIGMA}std={mu + N_SIGMA * sig:.1f}")
    ax.plot([], [], color="gray", lw=2, ls="--", label=rf"$\mu+{N_SIGMA}\sigma$")
    ax.set_title(tittel)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_terskel_omraader.png", dpi=150, bbox_inches="tight")
