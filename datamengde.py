from pathlib import Path
import struct
import numpy as np

MAPPE = Path.home() / "Desktop" / "MASTER" / "horten0033_nykube" / "data"
FIL   = MAPPE / "raa" / "0033_20240604_075149_SimradEcho.kmwcd"

# tid for hver ping fra datagram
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

# bredde på havbunnen
X = np.load(MAPPE / "X.npy")
Z = np.load(MAPPE / "Z.npy")
ping = np.load(MAPPE / "cube.npy", mmap_mode="r")[:, :, 250 - 200]
bunn = (ping > -20) & (Z <= -63) & (Z >= -72)
print(f"Bredde på havbunnen: x = {X[bunn].min():.1f} til {X[bunn].max():.1f} m, {X[bunn].max() - X[bunn].min():.0f} m")
