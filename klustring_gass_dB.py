import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import uniform_filter, label, find_objects, minimum, maximum

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"
PING0 = 200

THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 60.0   # grader og meter
OMRAADE_X = (-40, 40)
OMRAADE_Z = (-63, -5)       
K         = 10
VINDU     = (1, 10, 3)
N_SIGMA   = 4
PINGS_ROLIG = list(range(210, 282))

# krav for at klynge er gass
MIN_PIKSLER = 200
MIN_HOYDE   = 3.0
MIN_PINGER  = 5
DYPESTE_MAKS = -55.0

VIS_PING = 305

cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
B, S, P = cube.shape

theta = np.degrees(np.arctan2(X, -Z))
r     = np.hypot(X, Z)
maske = np.isfinite(theta) & (theta >= THETA_MIN) & (theta <= THETA_MAX) & (r < R_MAX)
bi, si = np.where(maske)
b0, b1, s0, s1 = bi.min(), bi.max() + 1, si.min(), si.max() + 1
sub    = cube[b0:b1, s0:s1, :]
m_sub  = maske[b0:b1, s0:s1]
X_sub, Z_sub = X[b0:b1, s0:s1], Z[b0:b1, s0:s1]
del cube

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
print(f"μ={mu:.2f} dB, σ={sig:.2f} dB, μ+{N_SIGMA}σ={T:.2f} dB")
over = np.isfinite(glatt) & (glatt > T)
print(f"{over.sum()} piksler over terskel")

# klustring
klumper, antall = label(over, structure=np.ones((3, 3, 3)))
print(f"{antall} klynger")
if antall == 0:
    raise SystemExit("Ingen piksler over terskel")

# egenskaper og krav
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
for i_p in np.flatnonzero(per_ping):
    print(f"ping {i_p + PING0}: {per_ping[i_p]}")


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

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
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
plt.savefig(DATA_DIR / "fig_klustring_tid.png", dpi=150, bbox_inches="tight")


i = VIS_PING - PING0
fig, ax = plt.subplots(figsize=(10, 6))
pc = ax.pcolormesh(X_sub, Z_sub, vis_bilde, cmap="jet", vmin=-50, vmax=10, shading="auto")
plt.colorbar(pc, label="Echo strength (dB)")
ax.scatter(X_sub[er_gass[:, :, i]],  Z_sub[er_gass[:, :, i]],  s=2, c="magenta", label="Detected as gas")
th_kant = np.radians(np.linspace(THETA_MIN, THETA_MAX, 200))
ax.plot(np.r_[0, R_MAX*np.sin(th_kant), 0], np.r_[0, -R_MAX*np.cos(th_kant), 0],
        color="black", lw=1.5, ls="--", label="Area used")
ax.set_xlabel("x (m)"); ax.set_ylabel("z (m)")
ax.legend(markerscale=6, loc="lower left")
plt.tight_layout()
plt.savefig(DATA_DIR / "fig_klustring_ping.png", dpi=150, bbox_inches="tight")
