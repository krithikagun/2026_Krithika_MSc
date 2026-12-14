import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

K_VALUES   = [1, 2, 3, 5, 8, 10]           # K for scoren
K_GOODNESS = list(range(1, 21))            # K for stabiliteten
N_SIGMA    = 5
REF_IDX    = 321 - 200                     # ping 321, brukes til terskelen
GAS_START, GAS_END = 299 - 200, 310 - 200

# pinger til stabiliteten, 200-283 og 326-357
BUFFER = 15
BG_IDX = np.r_[0:GAS_START - BUFFER, GAS_END + 1 + BUFFER:158]

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
n_pings  = cube.shape[2]
ping_nrs = np.arange(n_pings) + 200

# Plume Box i lineær skala
boks = (X >= 0) & (X <= 10) & (Z >= -60) & (Z <= -40)
L = 10.0 ** (cube[boks] / 10.0)


def idx_before(i, K):
    return list(range(max(0, i - K), i))

def idx_twosided(i, K):
    half, extra = K // 2, K % 2            # ekstra ping før hvis K er oddetall
    return list(range(max(0, i - half - extra), i)) + list(range(i + 1, min(n_pings, i + half + 1)))

def idx_after(i, K):
    return list(range(i + 1, min(n_pings, i + K + 1)))

def bakgrunn(stat, idx_func, i, K):
    idx = idx_func(i, K)
    return stat(L[:, idx], axis=1) if idx else None


def compute_scores(stat, idx_func, K):
    R_ref = L[:, REF_IDX] - bakgrunn(stat, idx_func, REF_IDX, K)
    R_ref = R_ref[np.isfinite(R_ref)]
    thresh = R_ref.mean() + N_SIGMA * R_ref.std()

    scores = np.full(n_pings, np.nan)
    for i in range(n_pings):
        BG = bakgrunn(stat, idx_func, i, K)
        if BG is None:
            continue
        R = L[:, i] - BG
        R = R[np.isfinite(R)]
        scores[i] = np.mean(R > thresh) * 100
    return scores

def goodness_delta(stat, idx_func, K):
    deltas = []
    for i, i_nxt in zip(BG_IDX[:-1], BG_IDX[1:]):
        if i_nxt != i + 1:
            continue
        BG_i, BG_nxt = bakgrunn(stat, idx_func, i, K), bakgrunn(stat, idx_func, i_nxt, K)
        if BG_i is None or BG_nxt is None:
            continue
        deltas.append(float(np.nanmean(np.abs(BG_nxt - BG_i))))
    return np.mean(deltas)


strategies = [("Before", idx_before), ("Both sides", idx_twosided), ("After", idx_after)]

# figur: score for hvert ping mean
colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(K_VALUES)))
fig1, axes1 = plt.subplots(3, 1, figsize=(13, 14), sharex=True)
for ax, (title, idx_func) in zip(axes1, strategies):
    ax.axvspan(GAS_START + 200, GAS_END + 200, color="orange", alpha=0.2, label="Gas pings")
    for K, color in zip(K_VALUES, colors):
        scores = compute_scores(np.nanmean, idx_func, K)
        valid = ~np.isnan(scores)
        utenfor = np.r_[scores[:GAS_START], scores[GAS_END + 1:]]
        print(f"{title}, K={K}: topp {np.nanmax(scores[GAS_START:GAS_END + 1]):.2f} %, uten gass {np.nanmean(utenfor):.2f} %")
        ax.plot(ping_nrs[valid], scores[valid], "o-", color=color, markersize=3, linewidth=1.5, label=f"K={K}")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(rf"Pixels above $\mu + {N_SIGMA}\sigma$ (%)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
axes1[0].legend(fontsize=8, loc="upper left", ncol=4)
axes1[-1].set_xlabel("Ping number", fontsize=11)
plt.tight_layout()
fig1.savefig(FIG_DIR / "k_sensitivity_score_profiler_mean.png", dpi=150, bbox_inches="tight")
plt.close(fig1)

# figur: stabilitet mot K, mean og median
fig2, axes2 = plt.subplots(3, 1, figsize=(10, 13), sharex=True, sharey=True)
for ax2, (title, idx_func), col in zip(axes2, strategies, ["royalblue", "firebrick", "seagreen"]):
    d_med  = [goodness_delta(np.nanmedian, idx_func, K) for K in K_GOODNESS]
    d_mean = [goodness_delta(np.nanmean,   idx_func, K) for K in K_GOODNESS]
    ax2.plot(K_GOODNESS, d_med,  "o-",  color=col, linewidth=2, markersize=6, label="Median")
    ax2.plot(K_GOODNESS, d_mean, "s--", color="black", linewidth=1.5, markersize=5, label="Mean")
    ax2.set_title(title, fontsize=14)
    ax2.set_ylabel("Average change in the background\nfrom one ping to the next", fontsize=12)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax2.tick_params(labelsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
axes2[-1].set_xlabel("K (number of pings in the background)", fontsize=13)
axes2[-1].set_xticks(K_GOODNESS)
plt.tight_layout()
fig2.savefig(FIG_DIR / "k_goodness_mean_median.png", dpi=150, bbox_inches="tight")
plt.close(fig2)
