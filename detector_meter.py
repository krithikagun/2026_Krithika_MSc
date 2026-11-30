# detector_meter.py
# Samme deteksjon som detector_horten0033.py (residual i dB, terskel μ+3σ fra
# pingene før gassen, rektangulært vindu), MEN vinduene er i METER:
# residualene legges først over på et jevnt x/z-rutenett, og vinduet flyttes der.
# Lager egne filer (*_meter.png), overskriver ingenting.

import subprocess
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from pathlib import Path

warnings.filterwarnings("ignore")
DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K = 10
N_SIGMA = 3
GAS_START, GAS_END = 299 - 200, 310 - 200
SHOW_PING = 105                       # ping 305
X_MIN, X_MAX, Z_MIN, Z_MAX = 0, 10, -60, -40
THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 60.0
DXZ = 0.1                             # rutenett: 0,1 m
MIN_ANDEL = 0.6                       # samme andel som før (f.eks. 6 av 9, 16 av 27)

# vindu: navn -> (bredde i x [m], høyde i z [m])
VINDUER = {
    "Small square 0.5 × 0.5 m":      (0.5, 0.5),
    "Square 1 × 1 m":                (1,   1),
    "Large square 2 × 2 m":          (2,   2),
    "Plume-shaped 0.5 × 2 m":        (0.5, 2),
    "Horizontal 2 × 0.5 m":          (2,   0.5),
}

print("Laster data ...")
cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)
X = np.load(DATA_DIR / "X.npy"); Z = np.load(DATA_DIR / "Z.npy")
n_beams, n_samp, n_pings = cube.shape
ping_nrs = np.arange(n_pings) + 200

print("Regner residualer (dB) ...")
R_all = np.full_like(cube, np.nan)
for i in range(1, n_pings):
    R_all[:, :, i] = cube[:, :, i] - np.nanmedian(cube[:, :, max(0, i - K):i], axis=2)

box_bs = (X >= X_MIN) & (X <= X_MAX) & (Z >= Z_MIN) & (Z <= Z_MAX)
ref = R_all[:, :, :GAS_START][box_bs]; ref = ref[np.isfinite(ref)]
mu, sigma = float(ref.mean()), float(ref.std())
T = mu + N_SIGMA * sigma
print(f"Terskel T = μ + {N_SIGMA}σ = {T:.2f} dB (samme som før)")

# ---------- jevnt x/z-rutenett, nærmeste (beam, sample) for hvert punkt ----------
print("Bygger x/z-rutenett ...")
xg = np.arange(-130, 130 + DXZ, DXZ); zg = np.arange(-70, 0 + DXZ, DXZ)
XG, ZG = np.meshgrid(xg, zg)                       # (Nz, Nx)
ok = np.isfinite(X) & np.isfinite(Z)
tre = cKDTree(np.column_stack([X[ok], Z[ok]]))
avst, idx = tre.query(np.column_stack([XG.ravel(), ZG.ravel()]))
flat = np.flatnonzero(ok.ravel())[idx]
rg = np.hypot(XG, ZG); thg = np.degrees(np.arctan2(XG, -ZG))
# bare punkter inne i viften (ikke lenger unna nærmeste sample enn en halv beam ved kanten)
inne = (avst.reshape(XG.shape) < 1.0) & (np.abs(thg) <= 75)
box_g = (XG >= X_MIN) & (XG <= X_MAX) & (ZG >= Z_MIN) & (ZG <= Z_MAX)
wc_g = (thg >= THETA_MIN) & (thg <= THETA_MAX) & (rg < R_MAX) & inne

def til_xz(A):
    out = A.ravel()[flat].reshape(XG.shape).astype(np.float32)
    out[~inne] = np.nan
    return out

def detekter(Rg, bredde, hoyde):
    B = np.where(np.isfinite(Rg), (Rg > T), False).astype(np.float32)
    nx = max(1, int(round(bredde / DXZ))); nz = max(1, int(round(hoyde / DXZ)))
    andel = uniform_filter(B, size=(nz, nx), mode="constant", cval=0.0)
    return (andel >= MIN_ANDEL) & inne

# ---------- alle pinger ----------
print("Kjører detektor for alle pinger (tar litt tid) ...")
omr = {"box": box_g, "whole image": inne, "water column, middle sector": wc_g}
scores = {(o, v): np.full(n_pings, np.nan) for o in omr for v in VINDUER}
for i in range(1, n_pings):
    Rg = til_xz(R_all[:, :, i])
    for v, (b, h) in VINDUER.items():
        G = detekter(Rg, b, h)
        for o, m in omr.items():
            scores[(o, v)][i] = G[m].sum()                 # antall piksler

# ---------- figur 1: ping 305, boks og hele bildet ----------
Rg = til_xz(R_all[:, :, SHOW_PING])
Bg = np.where(np.isfinite(Rg), Rg > T, False).astype(float); Bg[~inne] = np.nan
ext = [xg[0], xg[-1], zg[0], zg[-1]]
th = np.radians(np.linspace(THETA_MIN, THETA_MAX, 200))
print(f"\nPing {ping_nrs[SHOW_PING]}, antall detekterte piksler:")
for VIS in ["boks", "hele"]:
    fig, axes = plt.subplots(2, 4, figsize=(24, 10)); axes = axes.ravel(); axes[-1].axis("off")
    vmax = np.nanpercentile(np.abs(Rg[box_g]), 99)
    paneler = [("(a) Residual", Rg, dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)),
               (f"(b) Above μ+{N_SIGMA}σ", Bg, dict(cmap="Greys_r", vmin=0, vmax=1))]
    for v, (b, h) in VINDUER.items():
        G = detekter(Rg, b, h).astype(float); G[~inne] = np.nan
        paneler.append((v, G, dict(cmap="hot", vmin=0, vmax=1)))
        if VIS == "boks":
            print(f"  {v:26s} hele bildet {detekter(Rg,b,h)[inne].sum():7d}   "
                  f"vannkolonne midtsektor {detekter(Rg,b,h)[wc_g].sum():7d}   boks {detekter(Rg,b,h)[box_g].sum():7d}")
    for ax, bokstav, (tittel, A, kw) in zip(axes, "abcdefgh", paneler):
        im = ax.imshow(A, origin="lower", extent=ext, aspect="equal", interpolation="nearest", **kw)
        t = tittel if tittel.startswith("(") else f"({bokstav}) {tittel}"
        ax.set_title(t); ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
        if VIS == "boks":
            ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_MIN, Z_MAX)
        else:
            ax.plot(np.r_[0, R_MAX*np.sin(th), 0], np.r_[0, -R_MAX*np.cos(th), 0], color="cyan", lw=1, ls="--")
        if bokstav == "a":
            plt.colorbar(im, ax=ax, label="Residual (dB)")
    plt.tight_layout()
    ut = DATA_DIR / f"detector_pipeline_{VIS}_meter.png"
    fig.savefig(ut, dpi=150, bbox_inches="tight"); plt.close(fig)
    subprocess.run(["open", str(ut)])

# ---------- figur 2: detektert areal per ping (boks alene, og hele bildet for seg) ----------
farger = ["royalblue", "firebrick", "seagreen", "darkorange", "mediumpurple"]
for navn, paneler in [("boks", ["box"]), ("hele", ["whole image", "water column, middle sector"])]:
    fig, axes = plt.subplots(len(paneler), 1, figsize=(13, 4.5 * len(paneler)), sharex=True, squeeze=False)
    for ax, bokstav, o in zip(axes[:, 0], "ab", paneler):
        for v, c in zip(VINDUER, farger):
            sc = scores[(o, v)]; okp = np.isfinite(sc)
            ax.plot(ping_nrs[okp], sc[okp], "o-", color=c, lw=1.5, ms=3, label=v)
        ax.axvspan(299, 310, color="orange", alpha=0.2, label="Gas pings (299–310)")
        if len(paneler) > 1:
            ax.set_title(f"({bokstav}) {o.capitalize()}")
        ax.set_ylabel("Detected pixels")
        ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=9)
    axes[-1, 0].set_xlabel("Ping number")
    plt.tight_layout()
    ut2 = DATA_DIR / f"detector_score_profil_meter_{navn}.png"
    fig.savefig(ut2, dpi=150, bbox_inches="tight"); plt.close(fig)
    subprocess.run(["open", str(ut2)])

utenfor = np.r_[1:GAS_START, GAS_END + 1:n_pings]
for o in omr:
    print(f"\nAntall detekterte piksler, {o}:   gass-pinger (sum)   andre pinger (sum)   andre pinger (maks)")
    for v in VINDUER:
        sc = scores[(o, v)]
        print(f"  {v:26s} {np.nansum(sc[GAS_START:GAS_END+1]):10.0f} {np.nansum(sc[utenfor]):14.0f} {np.nanmax(sc[utenfor]):14.0f}")
print("\nFerdig!")
