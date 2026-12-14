import warnings
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter, label, find_objects, minimum, maximum

warnings.filterwarnings("ignore")
DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"
PING0 = 200

THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 65.0   # grader og meter
OMRAADE_X = (-40, 40)
OMRAADE_Z = (-63, -5)
K         = 10
VINDU     = (1, 10, 3)
N_SIGMA   = 3
PINGS_ROLIG = list(range(210, 282))

# krav for at klynge er gass
MIN_PIKSLER = 200
MIN_HOYDE   = 3.0
MIN_PINGER  = 5
DYPESTE_MAKS = -55.0

VIS_PING = 305

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
P = cube.shape[2]

theta = np.degrees(np.arctan2(X, -Z))
r     = np.hypot(X, Z)

# Detection Area
maske = (theta >= THETA_MIN) & (theta <= THETA_MAX) & (r < R_MAX)
bi, si = np.where(maske)
b0, b1, s0, s1 = bi.min(), bi.max() + 1, si.min(), si.max() + 1
sub    = np.array(cube[b0:b1, s0:s1, :])
m_sub  = maske[b0:b1, s0:s1]
X_sub, Z_sub = X[b0:b1, s0:s1], Z[b0:b1, s0:s1]

# residual
res = np.full(sub.shape, np.nan, dtype=np.float32)
for i in range(K, P):
    bg = np.nanmedian(sub[:, :, i - K:i], axis=2)
    res[:, :, i] = sub[:, :, i] - bg
res[~m_sub] = np.nan
vis_bilde = sub[:, :, VIS_PING - PING0].copy()
del sub

# glatting i 3D
ok   = np.isfinite(res)
sum_ = uniform_filter(np.where(ok, res, 0).astype(np.float32), size=VINDU, mode="nearest")
ant  = uniform_filter(ok.astype(np.float32), size=VINDU, mode="nearest")
with np.errstate(invalid="ignore"):
    glatt = (sum_ / ant).astype(np.float32)
glatt[~ok] = np.nan
del sum_, ant, res, ok

# terskel
rolig = glatt[:, :, [p - PING0 for p in PINGS_ROLIG]]
rolig = rolig[np.isfinite(rolig)]
mu, sig = float(np.mean(rolig)), float(np.std(rolig))
T = mu + N_SIGMA * sig
print(f"mu={mu:.2f} dB, std={sig:.2f} dB, mu+{N_SIGMA}std={T:.2f} dB")
over = np.isfinite(glatt) & (glatt > T)

# klustring
klumper, antall = label(over, structure=np.ones((3, 3, 3)))
print(f"{antall} klynger")

# krav for gass
idx      = np.arange(1, antall + 1)
n_pix    = np.bincount(klumper.ravel(), minlength=antall + 1)[1:]
Z3       = np.broadcast_to(Z_sub[:, :, None], klumper.shape)
z_min    = np.asarray(minimum(Z3, klumper, idx))
z_max    = np.asarray(maximum(Z3, klumper, idx))
hoyde    = z_max - z_min
boks     = find_objects(klumper)
p_start  = np.array([b[2].start for b in boks]) + PING0
p_slutt  = np.array([b[2].stop - 1 for b in boks]) + PING0
n_pinger = p_slutt - p_start + 1

beholdt = ((n_pix >= MIN_PIKSLER) & (hoyde >= MIN_HOYDE) & (n_pinger >= MIN_PINGER)
           & (z_min <= DYPESTE_MAKS))
beholdt_id = idx[beholdt]
print(f"Beholdt {beholdt.sum()} av {antall} klynger")
for k in beholdt_id[np.argsort(-n_pix[beholdt])]:
    j = k - 1
    print(f"{n_pix[j]} piksler, z {z_min[j]:.1f} til {z_max[j]:.1f} m, ping {p_start[j]}-{p_slutt[j]}")

er_gass  = np.isin(klumper, beholdt_id)
er_stoey = over & ~er_gass

per_ping = er_gass.sum(axis=(0, 1))
print(f"Flest piksler i ping {per_ping.argmax() + PING0} ({per_ping.max()})")

# klyngen delt i pingene før, under og etter gasspingene
for navn, a, b in [("282-298", 282, 298), ("299-310", 299, 310), ("311-312", 311, 312)]:
    del_ = er_gass[:, :, a - PING0:b - PING0 + 1]
    z = np.broadcast_to(Z_sub[:, :, None], del_.shape)[del_]
    print(f"ping {navn}: {del_.sum()} piksler ({del_.sum() / er_gass.sum() * 100:.1f} %), z {z.min():.1f} til {z.max():.1f} m")


pings = np.arange(P) + PING0
DZ = 0.5
z_kant = np.arange(OMRAADE_Z[0], OMRAADE_Z[1] + DZ, DZ)
DX = 1.0
x_kant = np.arange(OMRAADE_X[0], OMRAADE_X[1] + DX, DX)

def projeksjon(maske3d, akse_verdier, kanter):
    b, s, p = np.nonzero(maske3d)
    rad = np.clip(np.digitize(akse_verdier[b, s], kanter) - 1, 0, len(kanter) - 2)
    teller = np.zeros((len(kanter) - 1, P))
    np.add.at(teller, (rad, p), 1)
    return teller

plt.rcParams.update({"font.size": 13})
fig, axes = plt.subplots(2, 1, figsize=(12, 10))
for ax, akse, kanter, ylab, tittel in [
        (axes[0], Z_sub, z_kant, "z (m)", "(a) Depth over time"),
        (axes[1], X_sub, x_kant, "x (m)", "(b) Across track position over time")]:
    stoey = projeksjon(er_stoey, akse, kanter)
    gass  = projeksjon(er_gass,  akse, kanter)
    midt  = (kanter[:-1] + kanter[1:]) / 2
    ax.pcolormesh(pings, midt, np.where(stoey > 0, 1, np.nan), cmap=ListedColormap(["darkgray"]),
                  shading="nearest")
    ax.pcolormesh(pings, midt, np.where(gass > 0, 1, np.nan), cmap=ListedColormap(["red"]),
                  shading="nearest")
    ax.set_xlabel("Ping number"); ax.set_ylabel(ylab)
    ax.set_title(tittel)
    ax.grid(True, alpha=0.3)
axes[1].legend(handles=[Patch(color="red", label="Detected as gas"),
                        Patch(color="darkgray", label="Above threshold, not gas")], loc="upper left")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_klustring_tid.png", dpi=150, bbox_inches="tight")
plt.rcParams.update({"font.size": 10})


i = VIS_PING - PING0
fig, ax = plt.subplots(figsize=(10, 6))
pc = ax.pcolormesh(X_sub, Z_sub, vis_bilde, cmap="jet", vmin=-50, vmax=10, shading="auto")
plt.colorbar(pc, label="Echo strength (dB)")
ax.scatter(X_sub[er_gass[:, :, i]],  Z_sub[er_gass[:, :, i]],  s=2, c="magenta", label="Detected as gas")
th_kant = np.radians(np.linspace(THETA_MIN, THETA_MAX, 200))
ax.plot(np.r_[0, R_MAX*np.sin(th_kant), 0], np.r_[0, -R_MAX*np.cos(th_kant), 0],
        color="black", lw=1.5, ls="--", label="Detection Area")
ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.legend(markerscale=6, loc="lower left")
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_klustring_ping.png", dpi=150, bbox_inches="tight")
