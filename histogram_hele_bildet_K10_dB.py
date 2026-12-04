import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K        = 10
N_SIGMA  = 5
N_VALUES = [1, 2, 3, 4, 5]

C_GAS   = "crimson"
C_QUIET = "steelblue"

cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)

def img(p):
    return cube[:, :, p - 200]

def rolling_bg(p, K):
    idx = p - 200
    before = list(range(max(0, idx - K), idx))
    if not before:
        return None
    return np.nanmedian(cube[:, :, before], axis=2)

def get_residuals(ping_list):
    res = []
    for p in ping_list:
        BG = rolling_bg(p, K)
        if BG is None:
            continue
        R = img(p) - BG
        res.append(R[np.isfinite(R)])
    return np.concatenate(res) if res else np.array([])

def plot_4panel(R_bg, R_gas, mu, sigma, T, label_bg, label_gas, filename, c_gas=C_GAS):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    all_r = np.concatenate([R_bg, R_gas])
    lo, hi = all_r.min(), all_r.max()
    bins = np.arange(np.floor(lo) - 0.125, np.ceil(hi) + 0.5, 0.5)

    ax1 = axes[0]
    ax1.hist(R_bg,  bins=bins, alpha=0.6, color=C_QUIET, density=True, label=label_bg)
    ax1.hist(R_gas, bins=bins, alpha=0.6, color=c_gas,   density=True, label=label_gas)
    for k, ls in [(3, "-."), (4, "--")]:
        ax1.axvline(mu + k*sigma, color="black", ls=ls, lw=1.2, label=f"μ+{k}σ")
    ax1.axvline(T,  color="black", lw=2, label=f"μ+{N_SIGMA}σ")
    ax1.axvline(mu, color="green", lw=1.5, ls="--", label="μ")
    ax1.set_xlabel("Residual (dB)"); ax1.set_ylabel("Density")
    ax1.set_title("(a) All pixels")
    ax1.legend(fontsize=8, loc="upper left"); ax1.grid(True, alpha=0.3)

    for ax, n, bokstav in [(axes[1], 3, "b"), (axes[2], 4, "c"), (axes[3], 5, "d")]:
        Tn = mu + n * sigma
        tail_bg  = R_bg [R_bg  > Tn]
        tail_gas = R_gas[R_gas > Tn]
        t_max = max(tail_bg.max()  if len(tail_bg)  else Tn + 1,
                    tail_gas.max() if len(tail_gas) else Tn + 1)
        bt = np.arange(np.floor(Tn) - 0.125, np.ceil(t_max) + 0.5, 0.5)
        ax.hist(tail_bg, bins=bt, alpha=0.7, color=C_QUIET,
                weights=np.full(len(tail_bg), 100 / len(R_bg)), label=label_bg)
        ax.hist(tail_gas, bins=bt, alpha=0.7, color=c_gas,
                weights=np.full(len(tail_gas), 100 / len(R_gas)), label=label_gas)
        ax.axvline(Tn, color="black", lw=2, label=f"μ+{n}σ")
        ax.set_xlabel("Residual (dB)"); ax.set_ylabel("Pixels in the group (%)")
        ax.set_title(f"({bokstav}) Pixels above μ+{n}σ")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()

# hele bildet: u.gass vs m.gass
R_before = get_residuals(list(range(270, 282)))
R_gas    = get_residuals(list(range(299, 311)))
mu = float(np.mean(R_before)); sig = float(np.std(R_before)); T = mu + N_SIGMA*sig
print(f"μ={mu:.2f} dB, σ={sig:.2f} dB")
plot_4panel(R_before, R_gas, mu, sig, T,
            "No gas (pings 270–281)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2a_hele_bildet_K10_dB.png")

# andel over threshold for N
for navn, R in [("Uten gass", R_before), ("Gass", R_gas)]:
    print(f"{navn}: " + "  ".join(f"N={n}: {float(np.mean(R > mu + n * sig)) * 100:.4f}%" for n in N_VALUES))
