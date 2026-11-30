# terskel_omraader_dB.py
# Argument for at terskelen må settes PER OMRÅDE.
# Vannkolonne, havbunn og under havbunn i SAMME plot (kun pinger UTEN gass):
#   A: rå ekkostyrke [dB]             -> nivået er helt forskjellig
#   B: residual [dB] (ping - bakgrunn) -> alle rundt 0, men ulik bredde (σ)
# Terskelen μ + N·σ er tegnet inn for hvert område i sin egen farge.

import subprocess
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"
PING0   = 200
K       = 10                          # bakgrunn: median av K foregående pinger
N_SIGMA = 3                           # terskel = μ + N·σ
PINGS_UTEN = list(range(270, 282))    # 12 pinger uten gass (270–281)

OMRAADER = [   # (navn, (x_min, x_max, z_min, z_max), farge)
    ("Water column",      (-25, -15, -40, -30), "steelblue"),
    ("Seabed",            (-100, 100, -72, -63), "saddlebrown"),
    ("Below the seabed",  (-100, 100, -80, -72), "seagreen"),
]

print("Laster data ...")
cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
cube[cube <= -99.5] = np.nan           # gjør ingenting nå (kuben er i ekte dB, fyllverdier er allerede NaN)

resultat = []
for navn, (x0, x1, z0, z1), farge in OMRAADER:
    m = (X >= x0) & (X <= x1) & (Z >= z0) & (Z <= z1)
    data = cube[m]                     # (piksler, pinger) — bare dette området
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
print(f"\n{'Område':28s} {'':10s} {'μ':>8s} {'σ':>7s} {'μ+3σ':>8s} {'μ+4σ':>8s} {'μ+5σ':>8s}")
for ax, idx, tittel, xlabel in [
        (axes[0], 2, "(a) Raw echo strength", "Echo strength (dB)"),
        (axes[1], 3, "(b) Residual", "Residual (dB)")]:
    alle = np.concatenate([r[idx] for r in resultat])
    bins = np.arange(np.floor(alle.min()) - 0.125, np.ceil(alle.max()) + 0.5, 0.5)   # 0,5 dB per søyle (kuben er i 0,5-dB-steg)
    for navn, farge, *data in resultat:
        v = data[idx - 2]
        mu, sig = float(np.mean(v)), float(np.std(v))
        T = mu + N_SIGMA * sig
        ax.hist(v, bins=bins, alpha=0.45, color=farge, density=True,
                label=navn)
        ax.axvline(T, color=farge, lw=2, ls="--")
        print(f"{navn:28s} {('rå' if idx == 2 else 'residual'):10s} "
              f"{mu:8.1f} {sig:7.1f} {mu+3*sig:8.1f} {mu+4*sig:8.1f} {mu+5*sig:8.1f}")
    ax.plot([], [], color="gray", lw=2, ls="--", label=f"μ+{N_SIGMA}σ")
    ax.set_title(tittel)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.tight_layout()
ut = DATA_DIR / "fig_terskel_omraader.png"
plt.savefig(ut, dpi=150, bbox_inches="tight")
print(f"\nLagret: {ut.name}")
subprocess.run(["open", str(ut)])
