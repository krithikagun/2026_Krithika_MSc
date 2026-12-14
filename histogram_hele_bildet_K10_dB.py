import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

K        = 10
N_SIGMA  = 2
N_VALUES = [2, 3, 4]

C_GAS   = "crimson"
C_QUIET = "steelblue"

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")


def residualer(pinger):
    res = []
    for p in pinger:
        i = p - 200
        R = cube[:, :, i] - np.nanmedian(cube[:, :, i - K:i], axis=2)
        res.append(R[np.isfinite(R)])
    return np.concatenate(res)

def plot_4panel(R_bg, R_gas, mu, sigma, label_bg, label_gas, filename):
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(4, 1, figsize=(11, 18))
    axes = axes.ravel()

    all_r = np.concatenate([R_bg, R_gas])
    bins = np.arange(np.floor(all_r.min()) - 0.125, np.ceil(all_r.max()) + 0.5, 0.5)

    ax1 = axes[0]
    ax1.hist(R_bg,  bins=bins, alpha=0.6, color=C_QUIET, density=True, label=label_bg)
    ax1.hist(R_gas, bins=bins, alpha=0.6, color=C_GAS,   density=True, label=label_gas)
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
        bt = np.arange(np.floor(Tn) - 0.125, np.ceil(max(tail_bg.max(), tail_gas.max())) + 0.5, 0.5)
        ax.hist(tail_bg, bins=bt, alpha=0.7, color=C_QUIET,
                weights=np.full(len(tail_bg), 100 / len(R_bg)), label=label_bg)
        ax.hist(tail_gas, bins=bt, alpha=0.7, color=C_GAS,
                weights=np.full(len(tail_gas), 100 / len(R_gas)), label=label_gas)
        ax.axvline(Tn, color="black", lw=2, label=rf"$\mu+{n}\sigma$")
        ax.set_xlabel("Residual (dB)"); ax.set_ylabel("Pixels in the group (%)")
        ax.set_title(rf"({bokstav}) Pixels above $\mu+{n}\sigma$")
        ax.legend(fontsize=12); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    plt.rcParams.update({"font.size": 10})


R_uten = residualer(range(270, 282))
R_gas  = residualer(range(299, 311))
mu, sig = R_uten.mean(), R_uten.std()
print(f"mu={mu:.2f} dB, std={sig:.2f} dB")
plot_4panel(R_uten, R_gas, mu, sig, "No gas (pings 270-281)", "Gas (pings 299-310)",
            FIG_DIR / "hist_fig2a_hele_bildet_K10_dB.png")


for n in N_VALUES:
    u, g = np.mean(R_uten > mu + n * sig) * 100, np.mean(R_gas > mu + n * sig) * 100
    print(f"N={n}: uten gass {u:.3f} %, gass {g:.3f} %, rho={g / u:.1f}")
