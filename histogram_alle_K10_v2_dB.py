import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K        = 10
N_SIGMA  = 5
N_VALUES = [1, 2, 3, 4, 5]

# boks rundt plumen
X_MIN,  X_MAX  =   0,  10
Z_MIN,  Z_MAX  = -60, -40

# boks uten gass
X_MIN2, X_MAX2 = 20, 30
Z_MIN2, Z_MAX2 = -50, -30

C_GAS   = "crimson"
C_QUIET = "steelblue"

cube = np.load(DATA_DIR / "cube.npy").astype(float)
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")

def img(p):
    return cube[:, :, p - 200]

def rolling_bg(p, K):
    idx = p - 200
    before = list(range(max(0, idx - K), idx))
    if not before:
        return None
    return np.nanmedian(cube[:, :, before], axis=2)   # median i dB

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

box_gas   = (X >= X_MIN)  & (X <= X_MAX)  & (Z >= Z_MIN)  & (Z <= Z_MAX)
box_quiet = (X >= X_MIN2) & (X <= X_MAX2) & (Z >= Z_MIN2) & (Z <= Z_MAX2)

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
        pq = len(tail_bg)  / len(R_bg)  * 100
        pg = len(tail_gas) / len(R_gas) * 100
        rho_n = pg / pq if pq > 0 else float("inf")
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
        print(f"N={n}: {label_gas} {pg:.3f} %, {label_bg} {pq:.3f} %, ρ={rho_n:.1f}")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"μ={mu:.2f} dB, σ={sigma:.2f} dB\n")

# før gassen mot gass
R_before = get_residuals(list(range(200, 299)), box_gas)
R_gas    = get_residuals(list(range(299, 311)), box_gas)
mu2a = float(np.mean(R_before)); sig2a = float(np.std(R_before)); T2a = mu2a + N_SIGMA*sig2a
plot_4panel(R_before, R_gas, mu2a, sig2a, T2a,
            "No gas, before (pings 200–298)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2a_before_vs_gas_K10_dB.png")

# etter gassen mot gass
R_after = get_residuals(list(range(311, 358)), box_gas)
mu2b = float(np.mean(R_after)); sig2b = float(np.std(R_after)); T2b = mu2b + N_SIGMA*sig2b
plot_4panel(R_after, R_gas, mu2b, sig2b, T2b,
            "No gas, after (pings 311–357)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2b_after_vs_gas_K10_dB.png")

# før mot etter
plot_4panel(R_before, R_after, mu2a, sig2a, T2a,
            "No gas, before (pings 200–298)", "No gas, after (pings 311–357)",
            DATA_DIR / "hist_fig2c_before_vs_after_K10_dB.png", c_gas="darkorange")

# ping 305: boks med og uten gass
BG_305 = rolling_bg(305, K)
R_med  = (img(305) - BG_305)[box_gas];   R_med  = R_med[np.isfinite(R_med)]
R_uten = (img(305) - BG_305)[box_quiet]; R_uten = R_uten[np.isfinite(R_uten)]
plot_4panel(R_uten, R_med, mu2a, sig2a, T2a,
            f"Box away from the plume (x = {X_MIN2}–{X_MAX2} m, z = {Z_MIN2} to {Z_MAX2} m)",
            f"Box with the plume (x = {X_MIN}–{X_MAX} m, z = {Z_MIN} to {Z_MAX} m)",
            DATA_DIR / "hist_fig3_med_vs_uten_gass_K10_dB.png")

# andel over threshold for N
scenarios = {
    "No gas, before (pings 200–298)": R_before,
    "Gas (pings 299–310)":            R_gas,
    "No gas, after (pings 311–357)":  R_after,
}
colors_s = [C_QUIET, C_GAS, "darkorange"]
markers  = ["^", "D", "v"]

fig, ax = plt.subplots(figsize=(10, 6))
andeler = {}
for (label, R), color, marker in zip(scenarios.items(), colors_s, markers):
    fracs = []
    for n in N_VALUES:
        T = mu2a + n * sig2a
        fracs.append(float(np.mean(R > T)) * 100)
    andeler[label] = fracs
    ax.plot(N_VALUES, fracs, color=color, marker=marker,
            linewidth=2, markersize=8, label=label)

ax.axvline(N_SIGMA, color="black", lw=1.5, ls="--", label=f"N = {N_SIGMA}")
ax.set_xlabel("N  (threshold = μ + Nσ)", fontsize=12)
ax.set_ylabel("Pixels above the threshold (%)", fontsize=12)
ax.set_xticks(N_VALUES)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_yscale("log")
plt.tight_layout()
plt.savefig(DATA_DIR / "hist_fig4_andel_vs_N_K10_dB.png", dpi=150, bbox_inches="tight")
plt.close()

b, g, e = (andeler[k] for k in scenarios)
print("N   før %   gass %   etter %   ρ")
for i, n in enumerate(N_VALUES):
    rho = g[i] / b[i] if b[i] > 0 else float("inf")
    print(f"{n}  {b[i]:.3f}  {g[i]:.3f}  {e[i]:.3f}  {rho:.1f}")
