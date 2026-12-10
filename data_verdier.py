from pathlib import Path
import struct
import sys
import numpy as np

MAPPE = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIL   = MAPPE / "raa" / "0033_20240604_075149_SimradEcho.kmwcd"
PING_START, PING_END = 200, 357

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmall_reader import _open_kmall_or_kmwcd, _read_one_mwc

# datamengde
tider = []
with open(FIL, "rb") as f:
    while True:
        h = f.read(20)
        if len(h) < 20:
            break
        n, typ, sek, nsek = struct.unpack("<I4s4xII", h)
        if typ == b"#MWC":
            tider.append(sek + nsek * 1e-9)
        f.seek(n - 20, 1)

tid = tider[-1] - tider[0]
mb  = FIL.stat().st_size / 1e6
print(f"{len(tider)} pinger på {tid:.1f} s, {len(tider) / tid:.1f} pinger per sek")
print(f"{mb:.1f} MB, {mb / tid * 60:.0f} MB per min, {mb / tid * 3600 / 1000:.1f} GB per time")

# bredde på havbunnen i ping 200
X = np.load(MAPPE / "X.npy")
Z = np.load(MAPPE / "Z.npy")
ping = np.load(MAPPE / "cube.npy", mmap_mode="r")[:, :, 0]
bunn = (ping > -20) & (Z <= -63) & (Z >= -72)
print(f"Bredde på havbunnen: x = {X[bunn].min():.1f} til {X[bunn].max():.1f} m, {X[bunn].max() - X[bunn].min():.0f} m")

# oppsett fra ping 200
K, MWCIndex, _ = _open_kmall_or_kmwcd(str(FIL))
m  = _read_one_mwc(K, MWCIndex.iloc[PING_START])
rx = m["rxInfo"]
c, fs = float(rx["soundVelocity_mPerSec"]), float(rx["sampleFreq_Hz"])
vinkler = np.asarray(m["beamData"]["beamPointAngReVertical_deg"])
sektor  = np.asarray(m["beamData"]["beamTxSectorNum"])
print(f"{rx['numBeams']} beams, c = {c:.1f} m/s, fs = {fs:.1f} Hz, dr = {c / (2 * fs):.4f} m")
for s in np.unique(sektor):
    v = vinkler[sektor == s]
    print(f"Sektor {s}: {v.max():.1f} til {v.min():.1f} grader")

# frekvenser og dybde ved nadir
frekvenser, dybder = [], []
for i in range(PING_START, PING_END + 1):
    m  = _read_one_mwc(K, MWCIndex.iloc[i])
    bd = m["beamData"]
    frekvenser.append(tuple(int(round(f / 1e3)) for f in m["sectorData"]["centreFreq_Hz"]))
    v   = np.radians(np.asarray(bd["beamPointAngReVertical_deg"]))
    det = np.asarray(bd["detectedRangeInSamples"], dtype=float)
    dr  = m["rxInfo"]["soundVelocity_mPerSec"] / (2 * m["rxInfo"]["sampleFreq_Hz"])
    nadir = (np.abs(v) < np.radians(5)) & (det > 0)
    dybder.append(np.median(det[nadir] * dr * np.cos(v[nadir])))

print(f"Frekvenser (kHz) i partallspinger: {set(frekvenser[0::2])}, i oddetallspinger: {set(frekvenser[1::2])}")
print(f"Dybde ved nadir: median {np.median(dybder):.1f} m, min {np.min(dybder):.1f} m, maks {np.max(dybder):.1f} m")
