import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"
PING0 = 200

PINGS_UTEN = list(range(270, 282))
PINGS_GASS = list(range(299, 311))

OMRAADER = {
    "liten_boks":    ("Small Box",        (-25, -15, -40, -30)),
    "stor_boks":     ("Large Box",        (-100, 100, -63, 0)),
    "havbunn":       ("Seabed Box",       (-100, 100, -72, -63)),
    "under_havbunn": ("Below Seabed Box", (-100, 100, -80, -72)),
    "gass_boks":     ("Plume Box",        (0, 10, -60, -40)),
}

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")

def verdier(pings, maske):
    v = np.concatenate([cube[:, :, p - PING0][maske] for p in pings])
    return v[np.isfinite(v)]

for kort, (navn, (x0, x1, z0, z1)) in OMRAADER.items():
    maske = (X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)
    uten = verdier(PINGS_UTEN, maske)
    gass = verdier(PINGS_GASS, maske)

    lo = np.floor(min(uten.min(), gass.min()))
    hi = np.ceil(max(uten.max(), gass.max()))
    bins = np.arange(lo - 0.5, hi + 1.5, 1.0)   # 1 dB per søyle

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(uten, bins=bins, alpha=0.6, color="steelblue", density=True,
            label=f"No gas (pings {PINGS_UTEN[0]}–{PINGS_UTEN[-1]})")
    ax.hist(gass, bins=bins, alpha=0.6, color="crimson", density=True,
            label=f"Gas (pings {PINGS_GASS[0]}–{PINGS_GASS[-1]})")
    ax.set_xlabel("Echo strength (dB)")
    ax.set_ylabel("Density")
    ax.set_title(navn)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"fig_pdf_ekkostyrke_{kort}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"{navn}: snitt uten gass {np.mean(uten):.1f} dB, med gass {np.mean(gass):.1f} dB")
