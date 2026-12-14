import sys
import numpy as np
from pathlib import Path

DATA_DIR = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIL = DATA_DIR / "raa" / "0033_20240604_075149_SimradEcho.kmall"
PING_START, PING_END = 200, 357
K = 10

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmall_reader import _open_kmall_or_kmwcd, _read_one_mwc, KMALL

# tiden for hver ping
Kw, MWCIndex, _ = _open_kmall_or_kmwcd(str(FIL))
t = np.array([_read_one_mwc(Kw, MWCIndex.iloc[i])["header"]["dgdatetime"].timestamp()
              for i in range(PING_START, PING_END + 1)])

# posisjon og heading
Km = KMALL.kmall(str(FIL))
Km.index_file()
MRZ = Km.Index[Km.Index["MessageType"].astype(str).str.contains("MRZ")]
mrz = []
for _, rad in MRZ.iterrows():
    Km.FID.seek(rad["ByteOffset"], 0)
    d = Km.read_EMdgmMRZ()
    pi = d["pingInfo"]
    mrz.append((d["header"]["dgdatetime"].timestamp(), pi["latitude_deg"], pi["longitude_deg"],
                pi["headingVessel_deg"]))
mrz = np.array(sorted(mrz))


lat = np.interp(t, mrz[:, 0], mrz[:, 1])
lon = np.interp(t, mrz[:, 0], mrz[:, 2])
hdg = np.interp(t, mrz[:, 0], mrz[:, 3])

# til meter
R = 6371000.0
y = np.radians(lat - lat[0]) * R
x = np.radians(lon - lon[0]) * R * np.cos(np.radians(lat[0]))


retn = np.array([x[-1] - x[0], y[-1] - y[0]])
lengde = float(np.hypot(*retn))
retn /= lengde
langs = (x - x[0]) * retn[0] + (y - y[0]) * retn[1]
avvik = (x - x[0]) * retn[1] - (y - y[0]) * retn[0]

print(f"Tid pinger {PING_START}-{PING_END}: {t[-1] - t[0]:.1f} s")
print(f"Strekning: {lengde:.1f} m, fart {lengde / (t[-1] - t[0]):.2f} m/s")
print(f"Største avstand fra rett linje: {np.abs(avvik).max():.2f} m")
print(f"Heading: {hdg.min():.1f} til {hdg.max():.1f} grader")
print(f"Flytting per ping: {np.diff(langs).mean():.3f} m")
print(f"Flytting over K = {K} pinger: {(langs[K:] - langs[:-K]).mean():.2f} m")
