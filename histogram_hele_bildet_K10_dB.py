# histogram_hele_bildet_K10_dB.py
# Samme metode som histogram_alle_K10_v2_dB.py, men bruker HELE bildet
# (alle gyldige piksler) i stedet for en boks.
#   Residual: R_dB = C(p) - BG_dB,  BG_dB = median av K foregaaende ping (i dB)
#   Kun Fig 2a (FØR vs gass) og Fig 4 (andel over terskel).

import subprocess
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033"

K        = 10
N_SIGMA  = 5
N_VALUES = [1, 2, 3, 4, 5]   # terskler som testes i Fig 4

C_GAS   = "crimson"
C_QUIET = "steelblue"

print("Laster data ...")
cube = np.load(DATA_DIR / "cube.npy").astype(np.float32)   # float32 sparer minne
cube[cube <= -99.5] = np.nan           # gjør ingenting nå (kuben er i ekte dB, fyllverdier er allerede NaN)
n_beams, n_samp, n_pings = cube.shape
print(f"  Kube: {cube.shape}  — pings 200–{200 + n_pings - 1}")

def img(p):
    return cube[:, :, p - 200]

def rolling_bg(p, K):
    idx = p - 200
    before = list(range(max(0, idx - K), idx))
    if not before:
        return None
    return np.nanmedian(cube[:, :, before], axis=2)

def get_residuals(ping_list):
    # Hele bildet: alle piksler som har gyldig verdi
    res = []
    for p in ping_list:
        BG = rolling_bg(p, K)
        if BG is None:
            continue
        R = img(p) - BG
        res.append(R[np.isfinite(R)])
    return np.concatenate(res) if res else np.array([])

def plot_4panel(R_bg, R_gas, mu, sigma, T, label_bg, label_gas, filename, c_gas=C_GAS):
    fq  = float(np.mean(R_bg  > T)) * 100
    fg  = float(np.mean(R_gas > T)) * 100
    rho = fg / max(fq, 1e-12)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    all_r = np.concatenate([R_bg, R_gas])
    lo, hi = all_r.min(), all_r.max()   # hele området, ingenting kuttes bort
    # Kuben er i 0,5-dB-steg, så residualene (ping - median av 10) havner på
    # kvarte dB. Søyler på 0,5 dB får da med like mange verdier hver -> ingen kam.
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

    # (b), (c), (d): bare piksler over terskel for N = 3, 4, 5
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
        # Vekt: hver piksel teller som % av SIN gruppe, så grupper med
        # ulikt antall pinger kan sammenlignes direkte.
        ax.hist(tail_bg, bins=bt, alpha=0.7, color=C_QUIET,
                weights=np.full(len(tail_bg), 100 / len(R_bg)), label=label_bg)
        ax.hist(tail_gas, bins=bt, alpha=0.7, color=c_gas,
                weights=np.full(len(tail_gas), 100 / len(R_gas)), label=label_gas)
        ax.axvline(Tn, color="black", lw=2, label=f"μ+{n}σ")
        ax.set_xlabel("Residual (dB)"); ax.set_ylabel("Pixels in the group (%)")
        ax.set_title(f"({bokstav}) Pixels above μ+{n}σ")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        print(f"    N={n}: {label_gas}: {pg:.3f} %   {label_bg}: {pq:.3f} %   ρ={rho_n:.1f}")

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Lagret: {filename}")
    print(f"    μ={mu:.2f} dB  σ={sigma:.2f} dB  terskel μ+{N_SIGMA}σ={T:.2f} dB")
    subprocess.run(["open", str(filename)])
    return fq, fg, rho

# Fig 2a — hele bildet
print("\n--- Fig 2a (hele bildet): FØR (270-281) vs gass (299-310) ---")
print("  Regner residualer ... (kan ta et par minutter)")
R_before = get_residuals(list(range(270, 282)))   # 12 pinger, samme antall som gass
R_gas    = get_residuals(list(range(299, 311)))
print(f"  Antall piksler: FØR={len(R_before)}  gass={len(R_gas)}")
mu = float(np.mean(R_before)); sig = float(np.std(R_before)); T = mu + N_SIGMA*sig
plot_4panel(R_before, R_gas, mu, sig, T,
            "No gas (pings 270–281)", "Gas (pings 299–310)",
            DATA_DIR / "hist_fig2a_hele_bildet_K10_dB.png")

# Fig 4 — hele bildet
print("\n--- Fig 4 (hele bildet): andel over terskel for N=1..5 ---")
scenarios = {
    "Ikke-gass FØR (270–281)": (R_before, "gray",    "^"),
    "Gass (299–310)":          (R_gas,    "crimson", "D"),
}
fig, ax = plt.subplots(figsize=(10, 6))
for label, (R, color, marker) in scenarios.items():
    fracs = [float(np.mean(R > mu + n * sig)) * 100 for n in N_VALUES]
    ax.plot(N_VALUES, fracs, color=color, marker=marker,
            linewidth=2, markersize=8, label=label)
    print(f"  {label}: " + "  ".join(f"N={n}: {f:.4f}%" for n, f in zip(N_VALUES, fracs)))
ax.axvline(N_SIGMA, color="black", lw=1.5, ls="--", label=f"N={N_SIGMA} (valgt terskel)")
ax.set_xlabel("N  (terskel = μ + N·σ)", fontsize=12)
ax.set_ylabel("Andel piksler over terskel [%]", fontsize=12)
ax.set_title(f"HELE BILDET — andel over μ+N·σ (dB)\n"
             f"μ og σ fra FØR-pinger (270–281), K={K}", fontsize=12)
ax.set_xticks(N_VALUES)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
ax.set_yscale("log")
out4 = DATA_DIR / "hist_fig4_hele_bildet_K10_dB.png"
plt.tight_layout()
plt.savefig(out4, dpi=150, bbox_inches="tight")
plt.close()
print(f"  Lagret: {out4}")

print("\nFerdig!")
