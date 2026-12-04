import numpy as np
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K        = 10
N_VALUES = [1, 2, 3, 4, 5]

# boks rundt plumen
X_MIN, X_MAX =   0,  10
Z_MIN, Z_MAX = -60, -40

cube     = np.load(DATA_DIR / "cube.npy")
X        = np.load(DATA_DIR / "X.npy")
Z        = np.load(DATA_DIR / "Z.npy")
cube_lin = 10.0 ** (cube / 10.0)   # lineær istedenfor dB

def img(p):
    return cube_lin[:, :, p - 200]

def rolling_bg(p, K):
    idx = p - 200
    before = list(range(max(0, idx - K), idx))
    if not before:
        return None
    return np.nanmedian(cube_lin[:, :, before], axis=2)

def get_residuals(ping_list, box):
    res = []
    for p in ping_list:
        BG = rolling_bg(p, K)
        if BG is None:
            continue
        R = (img(p) - BG)[box]
        R = R[np.isfinite(R)]
        res.append(R)
    return np.concatenate(res) if res else np.array([])

box_gas = (X >= X_MIN) & (X <= X_MAX) & (Z >= Z_MIN) & (Z <= Z_MAX)

R_before = get_residuals(list(range(200, 299)), box_gas)
R_gas    = get_residuals(list(range(299, 311)), box_gas)
R_after  = get_residuals(list(range(311, 358)), box_gas)
mu  = float(np.mean(R_before))
sig = float(np.std(R_before))

# andel over threshold for N (lineær skala)
print("N   før %   gass %   etter %   ρ")
for n in N_VALUES:
    T = mu + n * sig
    b = float(np.mean(R_before > T)) * 100
    g = float(np.mean(R_gas    > T)) * 100
    e = float(np.mean(R_after  > T)) * 100
    print(f"{n}  {b:.3f}  {g:.3f}  {e:.3f}  {g / b:.1f}")
