import subprocess
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K        = 10         # endret fra 3 til 10
N_SIGMA  = 5
N_VALUES = [1, 2, 3, 4, 5]

X_MIN,  X_MAX  =   0,  10
Z_MIN,  Z_MAX  = -60, -40

X_MIN2, X_MAX2 = 20, 30
Z_MIN2, Z_MAX2 = -50, -30

C_GAS   = "crimson"
C_QUIET = "steelblue"

print("Laster data ...")
cube     = np.load(DATA_DIR / "cube.npy")
X        = np.load(DATA_DIR / "X.npy")
Z        = np.load(DATA_DIR / "Z.npy")
cube_lin = 10.0 ** (cube / 10.0)
n_beams, n_samp, n_pings = cube.shape
ping_nrs = np.arange(n_pings) + 200
print(f"  Kube: {cube.shape}  — pings {ping_nrs[0]}–{ping_nrs[-1]}")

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

box_gas   = (X >= X_MIN)  & (X <= X_MAX)  & (Z >= Z_MIN)  & (Z <= Z_MAX)
box_quiet = (X >= X_MIN2) & (X <= X_MAX2) & (Z >= Z_MIN2) & (Z <= Z_MAX2)

print(f"  Boks med gass:    [{X_MIN},{X_MAX}]×[{Z_MIN},{Z_MAX}]: {box_gas.sum()} piksler")
print(f"  Boks uten gass:   [{X_MIN2},{X_MAX2}]×[{Z_MIN2},{Z_MAX2}]: {box_quiet.sum()} piksler")

def plot_3panel(R_bg, R_gas, mu, sigma, T, label_bg, label_gas, filename, c_gas=C_GAS):
    fq  = float(np.mean(R_bg  > T)) * 100
    fg  = float(np.mean(R_gas > T)) * 100
    rho = fg / max(fq, 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    all_r = np.concatenate([R_bg, R_gas])
    edge  = np.percentile(np.abs(all_r), 99.5)
    bins  = np.linspace(-edge, edge, 120)

    ax1 = axes[0]
    ax1.hist(R_bg,  bins=bins, alpha=0.6, color=C_QUIET, density=True, label=label_bg)
    ax1.hist(R_gas, bins=bins, alpha=0.6, color=c_gas,   density=True, label=label_gas)
    ax1.axvline(T,  color="black", lw=2,   label=f"μ+{N_SIGMA}σ")
    ax1.axvline(mu, color="green", lw=1.5, ls="--", label="μ")
    ax1.set_xlabel("Residual (linear intensity)"); ax1.set_ylabel("Density")
    ax1.set_title("(a) Linear scale")
    ax1.legend(fontsize=8); ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.hist(R_bg,  bins=bins, alpha=0.6, color=C_QUIET, density=True, label=label_bg)
    ax2.hist(R_gas, bins=bins, alpha=0.6, color=c_gas,   density=True, label=label_gas)
    for k, ls, lbl in [(1,":",f"μ+1σ"), (3,"--","μ+3σ"), (N_SIGMA,"-",f"μ+{N_SIGMA}σ")]:
        ax2.axvline(mu + k*sigma, color="black", ls=ls, lw=1.2, label=lbl)
    ax2.axvline(mu, color="green", lw=1.5, ls="--", label="μ")
    ax2.set_yscale("log")
    ax2.set_xlabel("Residual (linear intensity)"); ax2.set_ylabel("Density (log scale)")
    ax2.set_title("(b) Log scale")
    ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

    ax3 = axes[2]
    tail_bg  = R_bg [R_bg  > T]
    tail_gas = R_gas[R_gas > T]
    tail_all = np.concatenate([tail_bg, tail_gas])
    t_max = np.percentile(tail_all, 99.5) if len(tail_all) else T
    bt = np.linspace(T, t_max, 60)
    ax3.hist(tail_bg,  bins=bt, alpha=0.7, color=C_QUIET, label=label_bg)
    ax3.hist(tail_gas, bins=bt, alpha=0.7, color=c_gas,   label=label_gas)
    ax3.axvline(T, color="black", lw=2, label=f"μ+{N_SIGMA}σ")
    ax3.set_xlabel("Residual (linear intensity)"); ax3.set_ylabel("Number of pixels")
    ax3.set_title(f"(c) Pixels above μ+{N_SIGMA}σ")
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)

    for ax in axes:
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Lagret: {filename}")
    print(f"    terskel T={T:.3e}  ({label_gas}: {fg:.3f} %,  {label_bg}: {fq:.3f} %,  ρ={rho:.1f})")
    return fq, fg, rho

# Fig 2a
print("\n--- Fig 2a: pooled FØR (200-298) vs gass (299-310) ---")
R_before = get_residuals(list(range(200, 299)), box_gas)
R_gas    = get_residuals(list(range(299, 311)), box_gas)
mu2a = float(np.mean(R_before)); sig2a = float(np.std(R_before)); T2a = mu2a + N_SIGMA*sig2a
plot_3panel(R_before, R_gas, mu2a, sig2a, T2a,
            "No gas, before (pings 200–298)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2a_before_vs_gas_K10.png")

# Fig 2b
print("\n--- Fig 2b: pooled ETTER (311-357) vs gass (299-310) ---")
R_after = get_residuals(list(range(311, 358)), box_gas)
mu2b = float(np.mean(R_after)); sig2b = float(np.std(R_after)); T2b = mu2b + N_SIGMA*sig2b
plot_3panel(R_after, R_gas, mu2b, sig2b, T2b,
            "No gas, after (pings 311–357)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2b_after_vs_gas_K10.png")

# Fig 2c
print("\n--- Fig 2c: FØR vs ETTER (kontroll, ingen gass) ---")
mu2c = float(np.mean(R_before)); sig2c = float(np.std(R_before)); T2c = mu2c + N_SIGMA*sig2c
plot_3panel(R_before, R_after, mu2c, sig2c, T2c,
            "No gas, before (pings 200–298)", "No gas, after (pings 311–357)",
            DATA_DIR / "hist_fig2c_before_vs_after_K10.png", c_gas="darkorange")

# Fig 3
print("\n--- Fig 3: ping 305, boks med gass vs uten gass ---")
BG_305 = rolling_bg(305, K)
R_med  = (img(305) - BG_305)[box_gas];   R_med  = R_med[np.isfinite(R_med)]
R_uten = (img(305) - BG_305)[box_quiet]; R_uten = R_uten[np.isfinite(R_uten)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
edge = np.percentile(np.abs(np.concatenate([R_med, R_uten])), 99.5)
bins = np.linspace(-edge, edge, 100)
lab_uten = f"Box away from the plume (x = {X_MIN2}–{X_MAX2} m, z = {Z_MIN2} to {Z_MAX2} m)"
lab_med  = f"Box with the plume (x = {X_MIN}–{X_MAX} m, z = {Z_MIN} to {Z_MAX} m)"
for ax, logy, tittel in [(axes[0], False, "(a) Linear scale"), (axes[1], True, "(b) Log scale")]:
    ax.hist(R_uten, bins=bins, alpha=0.6, color=C_QUIET, density=True, label=lab_uten)
    ax.hist(R_med,  bins=bins, alpha=0.6, color=C_GAS,   density=True, label=lab_med)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Residual (linear intensity)")
    ax.set_ylabel("Density (log scale)" if logy else "Density")
    ax.set_title(tittel)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    ax.grid(True, alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout()
out3 = DATA_DIR / "hist_fig3_med_vs_uten_gass_K10.png"
plt.savefig(out3, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Lagret: {out3}")

# Fig 4
print("\n--- Fig 4: andel over terskel for N=1..5 ---")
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
out4 = DATA_DIR / "hist_fig4_andel_vs_N_K10.png"
plt.tight_layout()
plt.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Lagret: {out4}")

b, g, e = (andeler[k] for k in scenarios)
print("\n   N    før %    gass %   etter %   rho(gass/før)  rho(gass/etter)")
for i, n in enumerate(N_VALUES):
    print(f"  {n:2d}  {b[i]:7.3f}  {g[i]:7.3f}  {e[i]:7.3f}   {g[i]/b[i]:10.1f}  {g[i]/e[i]:12.1f}")

subprocess.run(["open", str(out4)])
print("\nAlle figurer ferdig!")
