# pdf_ekkostyrke_havbunn_dB.py
# pdf av RÅ ekkostyrke [dB] ved havbunnen og under havbunnen, med og uten gass.
# Ingen bakgrunnssubtraksjon. Pikslene fra alle pingene i hver gruppe slås sammen.
# Lager én figur per område:
#   1) havbunn
#   2) under havbunn (samme bredde som havbunn)

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"
PING0 = 200

PINGS_UTEN = list(range(270, 282))   # 12 pinger uten gass (270–281)
PINGS_GASS = list(range(299, 311))   # 12 pinger med gass (299–310)

# Områder: (x_min, x_max, z_min, z_max) i meter
OMRAADER = {
    "havbunn":       ("Seabed",           (-100, 100, -72, -63)),
    "under_havbunn": ("Below the seabed", (-100, 100, -80, -72)),
}

print("Laster data ...")
cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
cube[cube <= -99.5] = np.nan           # fyllverdi = ingen gyldig sample

def verdier(pings, maske):
    v = np.concatenate([cube[:, :, p - PING0][maske] for p in pings])
    return v[np.isfinite(v)]

for kort, (navn, (x0, x1, z0, z1)) in OMRAADER.items():
    maske = (X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)
    uten = verdier(PINGS_UTEN, maske)
    gass = verdier(PINGS_GASS, maske)

    lo = np.floor(min(uten.min(), gass.min()))
    hi = np.ceil(max(uten.max(), gass.max()))
    bins = np.arange(lo - 0.5, hi + 1.5, 1.0)     # 1 dB per søyle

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
    ut = DATA_DIR / f"fig_pdf_ekkostyrke_{kort}.png"
    plt.savefig(ut, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Lagret: {ut.name}   snitt uten gass {np.mean(uten):.1f} dB, med gass {np.mean(gass):.1f} dB")

print("Ferdig!")
import subprocess
for kort in OMRAADER:
    subprocess.run(["open", str(DATA_DIR / f"fig_pdf_ekkostyrke_{kort}.png")])
