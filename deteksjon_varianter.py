import warnings
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree
from pathlib import Path

warnings.filterwarnings("ignore")
DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"

K = 10
N_SIGMA = 2
GAS_START, GAS_END = 299 - 200, 310 - 200
THETA_MIN, THETA_MAX, R_MAX = -39.0, 40.3, 65.0
DXZ = 0.1
ANDELER = [0.4, 0.5, 0.6, 0.7, 0.8]
VINDUER = {"0.5 x 0.5": (0.5, 0.5), "1 x 1": (1, 1), "2 x 2": (2, 2), "0.5 x 2": (0.5, 2), "2 x 0.5": (2, 0.5)}

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X = np.load(DATA_DIR / "X.npy"); Z = np.load(DATA_DIR / "Z.npy")
n_pings = cube.shape[2]

# residual i dB
R_all = np.full(cube.shape, np.nan, dtype=np.float32)
for i in range(1, n_pings):
    R_all[:, :, i] = cube[:, :, i] - np.nanmedian(cube[:, :, max(0, i - K):i], axis=2)

# terskler fra ping 201-298
theta = np.degrees(np.arctan2(X, -Z)); r = np.hypot(X, Z)
sektor = np.where(theta > THETA_MAX, 2, np.where(theta < THETA_MIN, 0, 1))

def terskel(maske):
    v = R_all[:, :, 1:GAS_START][maske]
    v = v[np.isfinite(v)]
    return float(v.mean() + N_SIGMA * v.std())

T_vk   = terskel((theta >= THETA_MIN) & (theta <= THETA_MAX) & (r < R_MAX))
T_boks = terskel((X >= 0) & (X <= 10) & (Z >= -60) & (Z <= -40))
T_sek  = [terskel((sektor == s) & (Z >= -70)) for s in range(3)]
print(f"Terskel per sektor: venstre {T_sek[0]:.2f} dB, midtre {T_sek[1]:.2f} dB, høyre {T_sek[2]:.2f} dB")

# rutenett i x og z
xg = np.arange(-130, 130 + DXZ, DXZ); zg = np.arange(-70, 0 + DXZ, DXZ)
XG, ZG = np.meshgrid(xg, zg)
ok = np.isfinite(X) & np.isfinite(Z)
avst, idx = cKDTree(np.column_stack([X[ok], Z[ok]])).query(np.column_stack([XG.ravel(), ZG.ravel()]))
flat = np.flatnonzero(ok.ravel())[idx]
rg = np.hypot(XG, ZG); thg = np.degrees(np.arctan2(XG, -ZG))
inne = (avst.reshape(XG.shape) < 1.0) & (np.abs(thg) <= 75)
midt_g = (thg >= THETA_MIN) & (thg <= THETA_MAX) & inne
omr_g = {"hele": inne, "midtre": midt_g & (rg < R_MAX)}
T_sek_g = np.where(thg > THETA_MAX, T_sek[2], np.where(thg < THETA_MIN, T_sek[0], T_sek[1])).astype(np.float32)

def til_xz(A):
    out = A.ravel()[flat].reshape(XG.shape).astype(np.float32)
    out[~inne] = np.nan
    return out

gass = np.zeros(n_pings, bool); gass[GAS_START:GAS_END + 1] = True
andre = ~gass; andre[0] = False
teller = {}
kart = {v: np.zeros(XG.shape, np.int32) for v in VINDUER}
z_falsk = {v: [] for v in VINDUER}

for i in range(1, n_pings):
    Rg = til_xz(R_all[:, :, i])
    fin = np.isfinite(Rg)
    merket = {"vannkolonne": (fin & (Rg > T_vk)).astype(np.float32),
              "boks": (fin & (Rg > T_boks)).astype(np.float32),
              "sektor": (fin & (Rg > T_sek_g)).astype(np.float32)}
    for v, (b, h) in VINDUER.items():
        for tnavn, M in merket.items():
            A = uniform_filter(M, size=(round(h / DXZ), round(b / DXZ)), mode="constant", cval=0.0)
            for a in (ANDELER if tnavn == "vannkolonne" else [0.6]):
                D = (A >= a) & inne
                for o, m in omr_g.items():
                    teller.setdefault((tnavn, a, v, o), np.zeros(n_pings))[i] = D[m].sum()
                if tnavn == "vannkolonne" and a == 0.6 and andre[i]:
                    kart[v] += D
                    z_falsk[v].append(ZG[D & omr_g["midtre"]])

def skriv(tnavn, a, o):
    return "; ".join(f"{v}: {teller[(tnavn, a, v, o)][gass].sum():.0f} / {teller[(tnavn, a, v, o)][andre].sum():.0f}"
                     for v in VINDUER)

print("\nGass (sum 299-310) / andre pinger (sum), detekterte piksler")
print("\nTabell 5.7, Detection Area, andel i vinduet:")
for a in ANDELER:
    print(f"  {a * 100:.0f} %: " + skriv("vannkolonne", a, "midtre"))
print("\nTerskel fra Plume Box, Detection Area: " + skriv("boks", 0.6, "midtre"))
print("\nTerskel per sektor, hele bildet: " + skriv("sektor", 0.6, "hele"))

print("\nFalske alarmer i hele bildet:")
for v in VINDUER:
    k = kart[v]
    print(f"  {v}: i de ytre sektorene {k[inne & ~midt_g].sum() / k.sum() * 100:.1f} %")
sc = teller[("vannkolonne", 0.6, "0.5 x 2", "hele")]
topp = np.argsort(-np.where(andre, sc, -1))[:8]
print("  Pinger uten gass med flest detekterte piksler (0.5 x 2): "
      + ", ".join(f"{i + 200} ({sc[i]:.0f})" for i in sorted(topp)))

print("\nFalske alarmer i Detection Area under z = -63 m:")
for v in VINDUER:
    z = np.concatenate(z_falsk[v])
    print(f"  {v}: {(z <= -63).sum()} av {len(z)}")
