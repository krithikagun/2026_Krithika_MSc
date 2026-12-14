import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from pathlib import Path

warnings.filterwarnings("ignore")
DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

K = 10
N_SIGMA = 2
GAS_START, GAS_END = 299 - 200, 310 - 200
SHOW_PING = 105                       # ping 305
X_MIN, X_MAX, Z_MIN, Z_MAX = 0, 10, -60, -40
THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 65.0
DXZ = 0.1
MIN_ANDEL = 0.6

VINDUER = {
    "Small square 0.5 x 0.5 m":      (0.5, 0.5),
    "Square 1 x 1 m":                (1,   1),
    "Large square 2 x 2 m":          (2,   2),
    "Plume-shaped 0.5 x 2 m":        (0.5, 2),
    "Horizontal 2 x 0.5 m":          (2,   0.5),
}

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X = np.load(DATA_DIR / "X.npy"); Z = np.load(DATA_DIR / "Z.npy")
n_pings = cube.shape[2]
ping_nrs = np.arange(n_pings) + 200

# residual i dB
R_all = np.full(cube.shape, np.nan, dtype=np.float32)
for i in range(1, n_pings):
    R_all[:, :, i] = cube[:, :, i] - np.nanmedian(cube[:, :, max(0, i - K):i], axis=2)

theta = np.degrees(np.arctan2(X, -Z)); r = np.hypot(X, Z)
wc_bs = (theta >= THETA_MIN) & (theta <= THETA_MAX) & (r < R_MAX)

# terskel fra Detection Area, ping 201-298
ref = R_all[:, :, 1:GAS_START][wc_bs]; ref = ref[np.isfinite(ref)]
T = float(ref.mean() + N_SIGMA * ref.std())
print(f"Terskel mu+{N_SIGMA}std = {T:.2f} dB")

# rutenett i x og z
xg = np.arange(-130, 130 + DXZ, DXZ); zg = np.arange(-70, 0 + DXZ, DXZ)
XG, ZG = np.meshgrid(xg, zg)
ok = np.isfinite(X) & np.isfinite(Z)
avst, idx = cKDTree(np.column_stack([X[ok], Z[ok]])).query(np.column_stack([XG.ravel(), ZG.ravel()]))
flat = np.flatnonzero(ok.ravel())[idx]
rg = np.hypot(XG, ZG); thg = np.degrees(np.arctan2(XG, -ZG))

inne = (avst.reshape(XG.shape) < 1.0) & (np.abs(thg) <= 75)
box_g = (XG >= X_MIN) & (XG <= X_MAX) & (ZG >= Z_MIN) & (ZG <= Z_MAX)
wc_g = (thg >= THETA_MIN) & (thg <= THETA_MAX) & (rg < R_MAX) & inne

def til_xz(A):
    out = A.ravel()[flat].reshape(XG.shape).astype(np.float32)
    out[~inne] = np.nan
    return out

def detekter(Rg, bredde, hoyde):
    B = np.where(np.isfinite(Rg), (Rg > T), False).astype(np.float32)
    andel = uniform_filter(B, size=(round(hoyde / DXZ), round(bredde / DXZ)), mode="constant", cval=0.0)
    return (andel >= MIN_ANDEL) & inne

# antall detekterte piksler
omr = {"Plume Box": box_g, "Whole Image": inne, "Detection Area": wc_g}
scores = {(o, v): np.full(n_pings, np.nan) for o in omr for v in VINDUER}
for i in range(1, n_pings):
    Rg = til_xz(R_all[:, :, i])
    for v, (b, h) in VINDUER.items():
        G = detekter(Rg, b, h)
        for o, m in omr.items():
            scores[(o, v)][i] = G[m].sum()


Rg = til_xz(R_all[:, :, SHOW_PING])
Bg = np.where(np.isfinite(Rg), Rg > T, False).astype(float); Bg[~inne] = np.nan
ext = [xg[0], xg[-1], zg[0], zg[-1]]
th = np.radians(np.linspace(THETA_MIN, THETA_MAX, 200))
print(f"Ping {ping_nrs[SHOW_PING]}, Plume Box:")
for VIS in ["boks", "hele"]:
    if VIS == "boks":
        plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
        fig = plt.figure(figsize=(6.3, 8.4))
        gs = fig.add_gridspec(3, 6, hspace=0.35, wspace=0.9)
        plass = [(0, 1), (0, 3), (1, 0), (1, 2), (1, 4), (2, 1), (2, 3)]
        axes = [fig.add_subplot(gs[r, c:c + 2]) for r, c in plass]
    else:
        plt.rcParams.update({"font.size": 10, "axes.titlesize": "large"})
        fig, axes = plt.subplots(7, 1, figsize=(14, 28))
    vmax = np.nanpercentile(np.abs(Rg[box_g]), 99)
    paneler = [("(a) Residual", Rg, dict(cmap="RdBu_r", vmin=-vmax, vmax=vmax)),
               (rf"(b) Above $\mu+{N_SIGMA}\sigma$", Bg, dict(cmap="Greys_r", vmin=0, vmax=1))]
    for v, (b, h) in VINDUER.items():
        D = detekter(Rg, b, h)
        G = D.astype(float); G[~inne] = np.nan
        paneler.append((v, G, dict(cmap="hot", vmin=0, vmax=1)))
        if VIS == "boks":
            print(f"{v}: {D[box_g].sum()}")
    for ax, bokstav, (tittel, A, kw) in zip(axes, "abcdefgh", paneler):
        im = ax.imshow(A, origin="lower", extent=ext, aspect="equal", interpolation="nearest", **kw)
        t = tittel if tittel.startswith("(") else f"({bokstav}) {tittel}"
        ax.set_title(t); ax.set_xlabel("x (m)")
        if VIS == "hele" or bokstav in "acf":
            ax.set_ylabel("z (m)")
        if VIS == "boks":
            ax.set_xlim(X_MIN, X_MAX); ax.set_ylim(Z_MIN, Z_MAX)
        else:
            ax.plot(np.r_[0, R_MAX*np.sin(th), 0], np.r_[0, -R_MAX*np.cos(th), 0], color="cyan", lw=1, ls="--")
        if bokstav == "a" and VIS == "boks":
            fig.colorbar(im, cax=ax.inset_axes([1.05, 0, 0.08, 1]))
        elif bokstav == "a":
            plt.colorbar(im, ax=ax, label="Residual (dB)")
    if VIS == "hele":
        plt.tight_layout()
    ut = FIG_DIR / f"detector_pipeline_{VIS}_meter.png"
    fig.savefig(ut, dpi=300 if VIS == "boks" else 150, bbox_inches="tight"); plt.close(fig)

farger = ["royalblue", "firebrick", "seagreen", "darkorange", "mediumpurple"]
for navn, paneler in [("boks", ["Plume Box"]), ("hele", ["Whole Image", "Detection Area"])]:
    fig, axes = plt.subplots(len(paneler), 1, figsize=(13, 4.5 * len(paneler)), sharex=True, squeeze=False)
    for ax, bokstav, o in zip(axes[:, 0], "ab", paneler):
        for v, c in zip(VINDUER, farger):
            sc = scores[(o, v)]; okp = np.isfinite(sc)
            ax.plot(ping_nrs[okp], sc[okp], "o-", color=c, lw=1.5, ms=3, label=v)
        ax.axvspan(299, 310, color="orange", alpha=0.2, label="Gas pings (299-310)")
        if len(paneler) > 1:
            ax.set_title(f"({bokstav}) {o}")
        ax.set_ylabel("Detected pixels")
        ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=9)
    axes[-1, 0].set_xlabel("Ping number")
    plt.tight_layout()
    ut2 = FIG_DIR / f"detector_score_profil_meter_{navn}.png"
    fig.savefig(ut2, dpi=150, bbox_inches="tight"); plt.close(fig)

utenfor = np.r_[1:GAS_START, GAS_END + 1:n_pings]
for o in omr:
    print(f"\n{o}: gass, andre, andre i ping 282-298")
    for v in VINDUER:
        sc = scores[(o, v)]
        print(f"{v}: {np.nansum(sc[GAS_START:GAS_END+1]):.0f}, {np.nansum(sc[utenfor]):.0f}, {np.nansum(sc[82:99]):.0f}")


FALSKE = [268, 269, 270, 271]
fig, axes = plt.subplots(len(FALSKE), 1, figsize=(16, 4.6 * len(FALSKE)))
for ax, p in zip(axes, FALSKE):
    Rg = til_xz(R_all[:, :, p - 200])
    over = np.where(np.isfinite(Rg), Rg > T, False).astype(float); over[~inne] = np.nan
    D = detekter(Rg, 0.5, 2).astype(float); D[~inne] = np.nan
    ax.imshow(over, origin="lower", extent=ext, aspect="equal", interpolation="nearest", cmap="Greys_r", vmin=0, vmax=1)
    ax.imshow(np.where(D == 1, 1.0, np.nan), origin="lower", extent=ext, aspect="equal", interpolation="nearest",
              cmap="autumn", vmin=1, vmax=2)
    ax.plot(np.r_[0, R_MAX * np.sin(th), 0], np.r_[0, -R_MAX * np.cos(th), 0], color="cyan", lw=1, ls="--")
    ax.set_title(rf"Ping {p}: pixels above $\mu+{N_SIGMA}\sigma$ (white) and detected pixels with the 0.5 x 2 m window (red), "
                 f"{int(np.nansum(D))} detected")
    ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_falske_alarmer_268_271.png", dpi=150, bbox_inches="tight")
