import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

K        = 10
N_SIGMA  = 2
N_VALUES = [1, 2, 3, 4, 5]
PINGS_FOER, PINGS_GASS, PINGS_ETTER = range(200, 299), range(299, 311), range(311, 358)

C_GAS   = "crimson"
C_QUIET = "steelblue"

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")

# Plume Box og Reference Box
plume = cube[(X >= 0) & (X <= 10) & (Z >= -60) & (Z <= -40)]
refer = cube[(X >= 20) & (X <= 30) & (Z >= -50) & (Z <= -30)]

def residualer(A, pinger):
    res = []
    for p in pinger:
        i = p - 200
        if i == 0:                  # ping 200 har ingen bakgrunn
            continue
        R = A[:, i] - np.nanmedian(A[:, max(0, i - K):i], axis=1)
        res.append(R[np.isfinite(R)])
    return np.concatenate(res)

def plot_4panel(R_bg, R_gas, mu, sigma, label_bg, label_gas, filename, c_gas=C_GAS):
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(4, 1, figsize=(11, 18))
    axes = axes.ravel()

    all_r = np.concatenate([R_bg, R_gas])
    bins = np.arange(np.floor(all_r.min()) - 0.125, np.ceil(all_r.max()) + 0.5, 0.5)

    ax1 = axes[0]
    ax1.hist(R_bg,  bins=bins, alpha=0.6, color=C_QUIET, density=True, label=label_bg)
    ax1.hist(R_gas, bins=bins, alpha=0.6, color=c_gas,   density=True, label=label_gas)
    for k, ls in [(3, "-."), (4, "--")]:
        ax1.axvline(mu + k*sigma, color="black", ls=ls, lw=1.2, label=rf"$\mu+{k}\sigma$")
    ax1.axvline(mu + N_SIGMA*sigma, color="black", lw=2, label=rf"$\mu+{N_SIGMA}\sigma$")
    ax1.axvline(mu, color="green", lw=1.5, ls="--", label=r"$\mu$")
    ax1.set_xlabel("Residual (dB)"); ax1.set_ylabel("Density")
    ax1.set_title("(a) All pixels")
    ax1.legend(fontsize=12, loc="upper left"); ax1.grid(True, alpha=0.3)

    for ax, n, bokstav in [(axes[1], 2, "b"), (axes[2], 3, "c"), (axes[3], 4, "d")]:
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
        ax.axvline(Tn, color="black", lw=2, label=rf"$\mu+{n}\sigma$")
        ax.set_xlabel("Residual (dB)"); ax.set_ylabel("Pixels in the group (%)")
        ax.set_title(rf"({bokstav}) Pixels above $\mu+{n}\sigma$")
        ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
        print(f"N={n}: {label_gas} {pg:.3f} %, {label_bg} {pq:.3f} %, rho={rho_n:.1f}")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    plt.rcParams.update({"font.size": 10})
    print(f"mu={mu:.2f} dB, std={sigma:.2f} dB\n")

# residualer i dB - Plume Box
G = plume.astype(float)
R_before = residualer(G, PINGS_FOER)
R_gas    = residualer(G, PINGS_GASS)
R_after  = residualer(G, PINGS_ETTER)
mu_b, sig_b = R_before.mean(), R_before.std()
mu_a, sig_a = R_after.mean(),  R_after.std()


plot_4panel(R_before, R_gas, mu_b, sig_b, "No gas, before (pings 201-298)", "Gas (pings 299-310)",
            FIG_DIR / "hist_fig2a_before_vs_gas_K10_dB.png")

plot_4panel(R_after, R_gas, mu_a, sig_a, "No gas, after (pings 311-357)", "Gas (pings 299-310)",
            FIG_DIR / "hist_fig2b_after_vs_gas_K10_dB.png")

plot_4panel(R_before, R_after, mu_b, sig_b, "No gas, before (pings 201-298)", "No gas, after (pings 311-357)",
            FIG_DIR / "hist_fig2c_before_vs_after_K10_dB.png", c_gas="darkorange")

plot_4panel(residualer(refer.astype(float), [305]), residualer(G, [305]), mu_b, sig_b,
            "Reference Box", "Plume Box", FIG_DIR / "hist_fig3_med_vs_uten_gass_K10_dB.png")


fig, ax = plt.subplots(figsize=(10, 6))
andeler = []
for (label, R), color, marker in zip([("No gas, before (pings 201-298)", R_before),
                                      ("Gas (pings 299-310)", R_gas),
                                      ("No gas, after (pings 311-357)", R_after)],
                                     [C_QUIET, C_GAS, "darkorange"], ["^", "D", "v"]):
    fracs = [np.mean(R > mu_b + n * sig_b) * 100 for n in N_VALUES]
    andeler.append(fracs)
    ax.plot(N_VALUES, fracs, color=color, marker=marker, linewidth=2, markersize=8, label=label)
ax.axvline(N_SIGMA, color="black", lw=1.5, ls="--", label=f"N = {N_SIGMA}")
ax.set_xlabel(r"N  (threshold = $\mu + N\sigma$)", fontsize=12)
ax.set_ylabel("Pixels above the threshold (%)", fontsize=12)
ax.set_xticks(N_VALUES)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_yscale("log")
plt.tight_layout()
plt.savefig(FIG_DIR / "hist_fig4_andel_vs_N_K10_dB.png", dpi=150, bbox_inches="tight")
plt.close()

def tabell(b, g, e):
    print("N   før %   gass %   etter %   rho")
    for n, bi, gi, ei in zip(N_VALUES, b, g, e):
        print(f"{n}  {bi:.3f}  {gi:.3f}  {ei:.3f}  {gi / bi if bi > 0 else float('inf'):.1f}")

print("dB:")
tabell(*andeler)

# median i lineær skala
L = 10.0 ** (plume / 10.0)
L_before, L_gas, L_after = (residualer(L, p) for p in (PINGS_FOER, PINGS_GASS, PINGS_ETTER))
mu_l, sig_l = L_before.mean(), L_before.std()
print("\nLineær:")
tabell(*([np.mean(R > mu_l + n * sig_l) * 100 for n in N_VALUES] for R in (L_before, L_gas, L_after)))
