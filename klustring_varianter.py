import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter, label, find_objects, minimum, maximum

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
PING0 = 200

THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 65.0
STORT_X, STORT_Z = (-40, 40), (-63, -5)
K = 10
VINDU = (1, 10, 3)
N_SIGMA = 3
PINGS_ROLIG = [p - PING0 for p in range(210, 282)]
MIN_PIKSLER, MIN_HOYDE, MIN_PINGER, DYPESTE_MAKS = 200, 3.0, 5, -55.0

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X = np.load(DATA_DIR / "X.npy")
Z = np.load(DATA_DIR / "Z.npy")
theta = np.degrees(np.arctan2(X, -Z))
r = np.hypot(X, Z)


def glatt_residual(maske):
    bi, si = np.where(maske)
    b0, b1, s0, s1 = bi.min(), bi.max() + 1, si.min(), si.max() + 1
    sub = np.asarray(cube[b0:b1, s0:s1, :], dtype=np.float32)
    res = np.full(sub.shape, np.nan, dtype=np.float32)
    for i in range(K, sub.shape[2]):
        res[:, :, i] = sub[:, :, i] - np.nanmedian(sub[:, :, i - K:i], axis=2)
    res[~maske[b0:b1, s0:s1]] = np.nan
    ok = np.isfinite(res)
    sum_ = uniform_filter(np.where(ok, res, 0).astype(np.float32), size=VINDU, mode="nearest")
    ant = uniform_filter(ok.astype(np.float32), size=VINDU, mode="nearest")
    with np.errstate(invalid="ignore"):
        glatt = (sum_ / ant).astype(np.float32)
    glatt[~ok] = np.nan
    return res, glatt, X[b0:b1, s0:s1], Z[b0:b1, s0:s1]


def klynger(glatt, X_sub, Z_sub, navn):
    rolig = glatt[:, :, PINGS_ROLIG]; rolig = rolig[np.isfinite(rolig)]
    T = rolig.mean() + N_SIGMA * rolig.std()
    klumper, antall = label(np.isfinite(glatt) & (glatt > T), structure=np.ones((3, 3, 3)))
    idx = np.arange(1, antall + 1)
    n_pix = np.bincount(klumper.ravel(), minlength=antall + 1)[1:]
    Z3 = np.broadcast_to(Z_sub[:, :, None], klumper.shape)
    z_min = np.asarray(minimum(Z3, klumper, idx)); z_max = np.asarray(maximum(Z3, klumper, idx))
    boks = find_objects(klumper)
    p0 = np.array([b[2].start for b in boks]) + PING0
    p1 = np.array([b[2].stop - 1 for b in boks]) + PING0
    beholdt = ((n_pix >= MIN_PIKSLER) & (z_max - z_min >= MIN_HOYDE) & (p1 - p0 + 1 >= MIN_PINGER)
               & (z_min <= DYPESTE_MAKS))
    print(f"\n{navn}: {beholdt.sum()} klynger beholdt")
    for k in idx[beholdt][np.argsort(-n_pix[beholdt])]:
        j = k - 1
        m = klumper[boks[j]] == k
        xs = np.broadcast_to(X_sub[boks[j][:2]][:, :, None], m.shape)[m]
        print(f"  ping {p0[j]}-{p1[j]}, x {xs.min():.1f} til {xs.max():.1f} m")


# Detection Area
midt = (theta >= THETA_MIN) & (theta <= THETA_MAX) & (r < R_MAX)
res, glatt, X_sub, Z_sub = glatt_residual(midt)
klynger(glatt, X_sub, Z_sub, "Detection Area")

# residualene uten og med glatting i ping 210-281
print("\nPing 210-281 i Detection Area:")
for navn, A in [("Uten glatting", res), ("Med glatting", glatt)]:
    v = A[:, :, PINGS_ROLIG]; v = v[np.isfinite(v)].astype(np.float64)
    mu, sig = v.mean(), v.std()
    print(f"  {navn}: std {sig:.2f} dB, {np.mean(v > mu + N_SIGMA * sig) * 100:.2f} % over mu+3std")

# større område
stort = (X >= STORT_X[0]) & (X <= STORT_X[1]) & (Z >= STORT_Z[0]) & (Z <= STORT_Z[1])
_, glatt, X_sub, Z_sub = glatt_residual(stort)
klynger(glatt, X_sub, Z_sub, "Større område")
