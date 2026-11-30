"""
k_sensitivity_mean.py
----------------------
Samme som k_sensitivity_horten0033.py, men bruker MEAN istedenfor MEDIAN
i bakgrunnsestimeringen.
Analyseboks er den samme som originalen: X=0–10 m, Z=-60 – -40 m.
Kjøres for å se om mean vs median påvirker godhetskriteriet og score-profilene.
"""

import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = __import__('pathlib').Path.home() / "Desktop" / "MASTER" / "horten0033"

K_VALUES   = [1, 2, 3, 5, 8, 10]
K_GOODNESS = list(range(1, 21))
N_SIGMA    = 5
REF_IDX    = 121   # referanseping: ping 321

# Original analyseboks
X_MIN, X_MAX = 0, 10
Z_MIN, Z_MAX = -60, -40

GAS_START_FILE = 299
GAS_END_FILE   = 310
GAS_START = GAS_START_FILE - 200
GAS_END   = GAS_END_FILE   - 200

BUFFER = 15
BG_IDX = np.concatenate([
    np.arange(0, GAS_START - BUFFER),
    np.arange(GAS_END + 1 + BUFFER, 158)
])

print("Laster data ...")
cube   = np.load(DATA_DIR / "cube.npy")
X      = np.load(DATA_DIR / "X.npy")
Z      = np.load(DATA_DIR / "Z.npy")

n_beams, n_samp, n_pings = cube.shape
ping_nrs = np.arange(n_pings) + 200
print(f"  Kube: {cube.shape}  — pings {ping_nrs[0]}–{ping_nrs[-1]}")

print("Konverterer dB til lineær ...")
cube_lin = 10.0 ** (cube / 10.0)

box_mask = (X >= X_MIN) & (X <= X_MAX) & (Z >= Z_MIN) & (Z <= Z_MAX)
n_box = int(box_mask.sum())
# Bare pikslene i boksen brukes i alle beregningene. Vi beholder bare dem, så det går raskere.
cube_lin = cube_lin[box_mask][:, None, :]
box_mask = np.ones((n_box, 1), dtype=bool)
print(f"  Analyseboks [{X_MIN},{X_MAX}] m × [{Z_MIN},{Z_MAX}] m: {n_box} piksler")

# Bruker nanmean istedenfor nanmedian
def bg_before(i, K):
    idx = list(range(max(0, i - K), i))
    if not idx: return None
    return np.nanmean(cube_lin[:, :, idx], axis=2)   # MEAN

def bg_twosided(i, K):
    half  = K // 2
    extra = K % 2
    before = list(range(max(0, i - half - extra), i))
    after  = list(range(i + 1, min(n_pings, i + half + 1)))
    idx = before + after
    if not idx: return None
    return np.nanmean(cube_lin[:, :, idx], axis=2)   # MEAN

def bg_after(i, K):
    idx = list(range(i + 1, min(n_pings, i + K + 1)))
    if not idx: return None
    return np.nanmean(cube_lin[:, :, idx], axis=2)   # MEAN

def bg_before_median(i, K):
    idx = list(range(max(0, i - K), i))
    if not idx: return None
    return np.nanmedian(cube_lin[:, :, idx], axis=2)

def bg_twosided_median(i, K):
    half, extra = K // 2, K % 2
    idx = list(range(max(0, i - half - extra), i)) + list(range(i + 1, min(n_pings, i + half + 1)))
    if not idx: return None
    return np.nanmedian(cube_lin[:, :, idx], axis=2)

def bg_after_median(i, K):
    idx = list(range(i + 1, min(n_pings, i + K + 1)))
    if not idx: return None
    return np.nanmedian(cube_lin[:, :, idx], axis=2)

def compute_scores(bg_func, K):
    BG_ref = bg_func(REF_IDX, K)
    if BG_ref is None:
        BG_ref = np.nanmean(cube_lin, axis=2)   # MEAN
    R_ref  = (cube_lin[:, :, REF_IDX] - BG_ref)[box_mask]
    R_ref  = R_ref[np.isfinite(R_ref)]
    mu     = float(np.nanmean(R_ref))
    sigma  = float(np.nanstd(R_ref))
    thresh = mu + N_SIGMA * sigma

    scores = np.full(n_pings, np.nan)
    for i in range(n_pings):
        BG = bg_func(i, K)
        if BG is None: continue
        R = (cube_lin[:, :, i] - BG)[box_mask]
        R = R[np.isfinite(R)]
        if len(R) == 0: continue
        scores[i] = np.mean(R > thresh) * 100
    return scores, thresh

def goodness_delta(bg_func, K):
    deltas = []
    for idx in range(len(BG_IDX) - 1):
        i     = int(BG_IDX[idx])
        i_nxt = int(BG_IDX[idx + 1])
        if i_nxt != i + 1:
            continue
        BG_i   = bg_func(i,     K)
        BG_nxt = bg_func(i_nxt, K)
        if BG_i is None or BG_nxt is None:
            continue
        diff = np.abs(BG_nxt[box_mask] - BG_i[box_mask])
        deltas.append(float(np.nanmean(diff)))
    return float(np.nanmean(deltas)) if deltas else np.nan

# ── FIGUR 1: Score-profiler ───────────────────────────────────────────────────
print("\nBeregner score-profiler ...")
strategies = [
    ("Before", bg_before),
    ("Both sides", bg_twosided),
    ("After", bg_after),
]

colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(K_VALUES)))
fig1, axes1 = plt.subplots(3, 1, figsize=(13, 14), sharex=True)

for ax, (title, bg_func) in zip(axes1, strategies):
    ax.axvspan(GAS_START_FILE, GAS_END_FILE, color="orange", alpha=0.2, label="Gas pings")
    for K, color in zip(K_VALUES, colors):
        scores, thresh = compute_scores(bg_func, K)
        valid = ~np.isnan(scores)
        utenfor = np.r_[scores[:GAS_START], scores[GAS_END + 1:]]
        print(f"  {title:10s} K={K:2d}: topp {np.nanmax(scores[GAS_START:GAS_END + 1]):5.2f} %,  snitt uten gass {np.nanmean(utenfor):4.2f} %,  maks uten gass {np.nanmax(utenfor):4.2f} %")
        ax.plot(ping_nrs[valid], scores[valid],
                "o-", color=color, markersize=3, linewidth=1.5, label=f"K={K}")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(f"Pixels above μ + {N_SIGMA}σ (%)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

axes1[0].legend(fontsize=8, loc="upper left", ncol=4)
axes1[-1].set_xlabel("Ping number", fontsize=11)
plt.tight_layout()
out1 = DATA_DIR / "k_sensitivity_score_profiler_mean.png"
fig1.savefig(out1, dpi=150, bbox_inches="tight")
plt.close(fig1)
print(f"\nFigur 1 lagret: {out1}")

# ── FIGUR 2: Godhetskriterie, mean og median i samme plott ───────────────────
print("\nBeregner godhetskriterie (Δ vs K) for mean og median ...")
strat_colors = ["royalblue", "firebrick", "seagreen"]
median_funcs = [bg_before_median, bg_twosided_median, bg_after_median]
# Ett panel per strategi, så alle kurvene synes. Median heltrukket, mean stiplet.
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax2, (title, bg_mean), bg_med, col in zip(axes2, strategies, median_funcs, strat_colors):
    d_med  = np.array([goodness_delta(bg_med,  K) for K in K_GOODNESS])
    d_mean = np.array([goodness_delta(bg_mean, K) for K in K_GOODNESS])
    ax2.plot(K_GOODNESS, d_med,  "o-",  color=col, linewidth=2, markersize=5, label="Median")
    ax2.plot(K_GOODNESS, d_mean, "s--", color="black", linewidth=1.3, markersize=4, label="Mean")
    ax2.set_title(title, fontsize=11)
    ax2.set_xlabel("K (number of pings in the background)", fontsize=11)
    ax2.set_xticks(K_GOODNESS[::2] + [K_GOODNESS[-1]] if K_GOODNESS[-1] % 2 == 0 else K_GOODNESS[::2])
    ax2.grid(True, alpha=0.3)
    print(f"\n  {title}:")
    for K, m, mn in zip(K_GOODNESS, d_med, d_mean):
        print(f"    K={K:2d}   median {m:.3e}   mean {mn:.3e}")
axes2[0].legend(fontsize=10)
axes2[0].set_ylabel("Average change in the background\nfrom one ping to the next", fontsize=11)
axes2[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
plt.tight_layout()
out2 = DATA_DIR / "k_goodness_mean_median.png"
fig2.savefig(out2, dpi=150, bbox_inches="tight")
plt.close(fig2)
print(f"\nFigur 2 lagret: {out2}")

import subprocess
for ut in (out1, out2):
    subprocess.run(["open", str(ut)])
