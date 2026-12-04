from pathlib import Path
import numpy as np
import sys

# konfig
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
K, MWCIndex, _ = _open_kmall_or_kmwcd(str(fpath))
n_total = len(MWCIndex)


# geometri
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


# les pings
slices = []
labels = []

for ping_i in range(PING_START, min(PING_END + 1, n_total)):
    try:
        mwc = _read_one_mwc(K, MWCIndex.iloc[ping_i])
        ba  = mwc['beamData']['sampleAmplitude05dB_p']
        nb  = mwc['rxInfo']['numBeams']
        ba  = ba[:nb-1]

        W = np.full((N_BEAMS, TARGET), np.float32(-100.0))
        for b in range(min(len(ba), N_BEAMS)):
            r  = np.asarray(ba[b], np.float32)
            ln = min(len(r), TARGET)
            W[b, :ln] = r[:ln]
        W[W <= np.float32(-99.5)] = np.nan
        W = W * 0.5   #fra 0.5db til db

        slices.append(W)
        label = 1 if GAS_START <= ping_i <= GAS_END else 0
        labels.append(label)

    except Exception as e:
        print(f"  Ping {ping_i} feil: {e}")

cube   = np.stack(slices, axis=2).astype(np.float32)
labels = np.array(labels, dtype=np.int8)

n_gas = labels.sum()
n_bg  = (labels == 0).sum()
print(f"\nKube: {cube.shape}  ({n_gas} gass-pings, {n_bg} bakgrunn-pings)")

# lagre
np.save(OUT_DIR / "cube.npy",   cube)
np.save(OUT_DIR / "labels.npy", labels)
np.save(OUT_DIR / "X.npy",      X_ref)
np.save(OUT_DIR / "Z.npy",      Z_ref)
