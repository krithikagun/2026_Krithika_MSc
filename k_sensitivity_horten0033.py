import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIG_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "figurer"

K_VALUES   = [1, 2, 3, 5, 8, 10, 15, 20]   # K for scoren
K_GOODNESS = list(range(1, 21))            # K for stabiliteten
N_SIGMA    = 5
REF_IDX    = 321 - 200                     # ping 321, brukes til terskelen
GAS_START, GAS_END = 299 - 200, 310 - 200

# pinger til stabiliteten: 200-283 og 326-357
BUFFER = 15
BG_IDX = np.r_[0:GAS_START - BUFFER, GAS_END + 1 + BUFFER:158]

cube = np.load(DATA_DIR / "cube.npy", mmap_mode="r")
X    = np.load(DATA_DIR / "X.npy")
Z    = np.load(DATA_DIR / "Z.npy")
n_pings  = cube.shape[2]
ping_nrs = np.arange(n_pings) + 200

# Plume Box i lineær skala, (piksler, pinger)
boks = (X >= 0) & (X <= 10) & (Z >= -60) & (Z <= -40)
L = 10.0 ** (cube[boks] / 10.0)


def bg_before(i, K):
    idx = list(range(max(0, i - K), i))
    return np.nanmedian(L[:, idx], axis=1) if idx else None

def bg_twosided(i, K):
    half, extra = K // 2, K % 2            # ekstra ping før hvis K er oddetall
    idx = list(range(max(0, i - half - extra), i)) + list(range(i + 1, min(n_pings, i + half + 1)))
    return np.nanmedian(L[:, idx], axis=1) if idx else None

def bg_after(i, K):
    idx = list(range(i + 1, min(n_pings, i + K + 1)))
    return np.nanmedian(L[:, idx], axis=1) if idx else None


def compute_scores(bg_func, K):
    R_ref = L[:, REF_IDX] - bg_func(REF_IDX, K)
    R_ref = R_ref[np.isfinite(R_ref)]
    thresh = R_ref.mean() + N_SIGMA * R_ref.std()

    scores = np.full(n_pings, np.nan)
    for i in range(n_pings):
        BG = bg_func(i, K)
        if BG is None:
            continue
        R = L[:, i] - BG
        R = R[np.isfinite(R)]
        scores[i] = np.mean(R > thresh) * 100
    return scores

def goodness_delta(bg_func, K):
    deltas = []
    for i, i_nxt in zip(BG_IDX[:-1], BG_IDX[1:]):
        if i_nxt != i + 1:
            continue
        BG_i, BG_nxt = bg_func(i, K), bg_func(i_nxt, K)
        if BG_i is None or BG_nxt is None:
            continue
        deltas.append(float(np.nanmean(np.abs(BG_nxt - BG_i))))
    return np.mean(deltas)


strategies = [("Before", bg_before), ("Both sides", bg_twosided), ("After", bg_after)]

# figur: score for hvert ping
colors = plt.cm.plasma(np.linspace(0.05, 0.9, len(K_VALUES)))
fig1, axes1 = plt.subplots(3, 1, figsize=(13, 14), sharex=True)
for ax, (title, bg_func) in zip(axes1, strategies):
    ax.axvspan(GAS_START + 200, GAS_END + 200, color="orange", alpha=0.2, label="Gas pings")
    for K, color in zip(K_VALUES, colors):
        scores = compute_scores(bg_func, K)
        valid = ~np.isnan(scores)
        utenfor = np.r_[scores[:GAS_START], scores[GAS_END + 1:]]
        print(f"{title}, K={K}: topp {np.nanmax(scores[GAS_START:GAS_END + 1]):.2f} %, uten gass {np.nanmean(utenfor):.2f} %")
        ax.plot(ping_nrs[valid], scores[valid], "o-", color=color, markersize=3, linewidth=1.5, label=f"K={K}")
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(f"Pixels above μ + {N_SIGMA}σ (%)", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
axes1[0].legend(fontsize=8, loc="upper left", ncol=5)
axes1[-1].set_xlabel("Ping number", fontsize=11)
plt.tight_layout()
fig1.savefig(FIG_DIR / "k_sensitivity_score_profiler.png", dpi=150, bbox_inches="tight")
plt.close(fig1)

# figur: stabilitet mot K
fig2, ax2 = plt.subplots(figsize=(9, 5))
for (title, bg_func), col, stil, z in zip(strategies, ["firebrick", "royalblue", "seagreen"],
                                          ["s--", "o-", "o-"], [3, 2, 1]):
    deltas = [goodness_delta(bg_func, K) for K in K_GOODNESS]
    ax2.plot(K_GOODNESS, deltas, stil, color=col, linewidth=2, markersize=5, label=title, zorder=z)
ax2.set_xlabel("K (number of pings in the background)", fontsize=12)
ax2.set_ylabel("Average change in the background\nfrom one ping to the next", fontsize=11)
ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
ax2.set_xticks(K_GOODNESS)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
fig2.savefig(FIG_DIR / "k_goodness_criterion.png", dpi=150, bbox_inches="tight")
plt.close(fig2)
