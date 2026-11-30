from pathlib import Path
import numpy as np
import sys
import matplotlib.pyplot as plt

# ── KONFIG ────────
DATA_DIR = Path("/Volumes/DSB data/MBES data, Horten 2024/Horten_CO2_seep_dag1")
FIL      = "0033_20240604_075149_SimradEcho.kmall"
OUT_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PING_START = 200   # første ping vi leser
PING_END   = 357   # siste ping vi leser
GAS_START  = 299   # første gass ping
GAS_END    = 310   # siste gass ping

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from kmall_reader import _open_kmall_or_kmwcd, _read_one_mwc


fpath = DATA_DIR / FIL
print(f"Leser: {fpath.name}")
K, MWCIndex, _ = _open_kmall_or_kmwcd(str(fpath))
n_total = len(MWCIndex)
print(f"Totalt pings i filen: {n_total}")
print(f"Vi tar pings {PING_START}–{PING_END} ({PING_END - PING_START + 1} pings)\n")

# ── GEOMETRI ──
mwc_ref = _read_one_mwc(K, MWCIndex.iloc[PING_START])
ba_ref  = mwc_ref['beamData']['sampleAmplitude05dB_p']
nb_ref  = mwc_ref['rxInfo']['numBeams']
ba_ref  = ba_ref[:nb_ref-1]
TARGET  = max(len(r) for r in ba_ref)
N_BEAMS = nb_ref - 1

angles = np.asarray(mwc_ref['beamData']['beamPointAngReVertical_deg'], dtype=float)
ss = mwc_ref['rxInfo']['soundVelocity_mPerSec']
sf = mwc_ref['rxInfo']['sampleFreq_Hz']

dr = float(ss) / (2.0 * float(sf))

ranges     = np.arange(TARGET, dtype=np.float32) * dr
angles_rad = np.deg2rad(angles[:N_BEAMS]).astype(np.float32)
X_ref = np.outer(np.sin(angles_rad), ranges).astype(np.float32)
Z_ref = -np.outer(np.cos(angles_rad), ranges).astype(np.float32)

print(f"Geometri: {N_BEAMS} beams, {TARGET} samples, dr={dr:.4f} m/sample")
print(f"X: [{X_ref.min():.1f}, {X_ref.max():.1f}] m")
print(f"Z: [{Z_ref.min():.1f}, {Z_ref.max():.1f}] m\n")

# ── LES PINGS ──
slices = []
labels = []

for ping_i in range(PING_START, min(PING_END + 1, n_total)):
    try:
        mwc = _read_one_mwc(K, MWCIndex.iloc[ping_i])
        ba  = mwc['beamData']['sampleAmplitude05dB_p']
        nb  = mwc['rxInfo']['numBeams']
        ba  = ba[:nb-1]
        ml  = max(len(r) for r in ba)

        W = np.full((N_BEAMS, TARGET), np.float32(-100.0))
        for b in range(min(len(ba), N_BEAMS)):
            r  = np.asarray(ba[b], np.float32)
            ln = min(len(r), TARGET)
            W[b, :ln] = r[:ln]
    #    W[W <= np.float32(-99.5)] = np.nan
        W[W <= np.float32(-99.5)] = np.nan
        W = W * 0.5   # fra 0,5-dB-steg til dB

        slices.append(W)
        label = 1 if GAS_START <= ping_i <= GAS_END else 0
        labels.append(label)

    except Exception as e:
        print(f"  Ping {ping_i} feil: {e}")

    if (ping_i - PING_START + 1) % 50 == 0:
        print(f"  {ping_i - PING_START + 1}/{PING_END - PING_START + 1} lest ...")

cube   = np.stack(slices, axis=2).astype(np.float32)
labels = np.array(labels, dtype=np.int8)

n_gas = labels.sum()
n_bg  = (labels == 0).sum()
print(f"\nKube: {cube.shape}  ({n_gas} gass-pings, {n_bg} bakgrunn-pings)")
print(f"Minnebruk: {cube.nbytes / 1e6:.1f} MB")

# ── LAGRE ───
np.save(OUT_DIR / "cube.npy",   cube)
np.save(OUT_DIR / "labels.npy", labels)
np.save(OUT_DIR / "X.npy",      X_ref)
np.save(OUT_DIR / "Z.npy",      Z_ref)
print(f"\nLagret til: {OUT_DIR}")

# ── SANITY-PLOT ──
gas_idx = int(np.where(labels == 1)[0][len(np.where(labels==1)[0])//2])  # midtre gass ping
bg_idx  = 10  # en bakgrunnsping

fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Horten 0033 — gass vs bakgrunn", fontsize=13)

vmin = float(np.nanpercentile(cube[:, :, gas_idx], 5))
vmax = float(np.nanpercentile(cube[:, :, gas_idx], 95))

for row, (idx, tittel) in enumerate([(bg_idx, "Bakgrunn (label=0)"),
                                      (gas_idx, "GASS (label=1)")]):
    W = cube[:, :, idx]
    axes[row, 0].imshow(np.ma.masked_invalid(W).T, aspect="auto", origin="lower",
                        vmin=vmin, vmax=vmax, cmap="jet")
    axes[row, 0].set_title(tittel)
    axes[row, 0].set_xlabel("Beam"); axes[row, 0].set_ylabel("Sample")

    im = axes[row, 1].pcolormesh(X_ref, Z_ref, np.ma.masked_invalid(W),
                                  shading="nearest", vmin=vmin, vmax=vmax, cmap="jet")
    axes[row, 1].set_xlabel("X (m)"); axes[row, 1].set_ylabel("Z (m)")
    axes[row, 1].set_aspect("equal")
    axes[row, 1].set_title(f"Wedge — {tittel}")
    plt.colorbar(im, ax=axes[row, 1])

plt.tight_layout()
plt.savefig(OUT_DIR / "sanity.png", dpi=150)
plt.close()
print(f"Sanity-plot: {OUT_DIR / 'sanity.png'}")
print("\nFerdig! ✓")
print(f"Gass-pings: {n_gas}, Bakgrunn: {n_bg}")
print("Neste steg: kjør K-sensitivity på denne kuben!")
