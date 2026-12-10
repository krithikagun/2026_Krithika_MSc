from pathlib import Path
import numpy as np
import sys


DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data" / "raa"
FIL      = "0033_20240604_075149_SimradEcho.kmall"
OUT_DIR  = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PING_START = 200   # første ping vi leser
PING_END   = 357   # siste ping vi leser

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from kmall_reader import _open_kmall_or_kmwcd, _read_one_mwc


fpath = DATA_DIR / FIL
K, MWCIndex, _ = _open_kmall_or_kmwcd(str(fpath))
n_total = len(MWCIndex)


# geometri
mwc_ref = _read_one_mwc(K, MWCIndex.iloc[PING_START])
ba_ref  = mwc_ref['beamData']['sampleAmplitude05dB_p']
N_BEAMS = mwc_ref['rxInfo']['numBeams']
TARGET  = max(len(r) for r in ba_ref)

angles = np.asarray(mwc_ref['beamData']['beamPointAngReVertical_deg'], dtype=float)
ss = mwc_ref['rxInfo']['soundVelocity_mPerSec']
sf = mwc_ref['rxInfo']['sampleFreq_Hz']

dr = float(ss) / (2.0 * float(sf))

ranges     = np.arange(TARGET, dtype=np.float32) * dr
angles_rad = np.deg2rad(angles).astype(np.float32)
X_ref = np.outer(np.sin(angles_rad), ranges)
Z_ref = -np.outer(np.cos(angles_rad), ranges)

print(f"Geometri: {N_BEAMS} beams, {TARGET} samples, dr={dr:.4f} m/sample")


# les pings
slices = []

for ping_i in range(PING_START, min(PING_END + 1, n_total)):
    mwc = _read_one_mwc(K, MWCIndex.iloc[ping_i])
    ba  = mwc['beamData']['sampleAmplitude05dB_p']

    W = np.full((N_BEAMS, TARGET), np.nan, dtype=np.float32)
    for b in range(min(len(ba), N_BEAMS)):
        r  = np.asarray(ba[b], np.float32)
        ln = min(len(r), TARGET)
        W[b, :ln] = r[:ln]
    W = W * 0.5   #fra 0.5db til db

    slices.append(W)

cube = np.stack(slices, axis=2)
print(f"Kube: {cube.shape}")

# lagre
np.save(OUT_DIR / "cube.npy",   cube)
np.save(OUT_DIR / "X.npy",      X_ref)
np.save(OUT_DIR / "Z.npy",      Z_ref)
