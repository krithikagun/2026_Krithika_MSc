import numpy as np
from pathlib import Path
import sys
from scipy.io import loadmat


# pek på mappa "kmall-master" som ligger ved siden av denne fila
sys.path.insert(0, str((Path(__file__).resolve().parent / "kmall-master").resolve()))

import KMALL

def _open_kmall_or_kmwcd(infile: str):
    """Open the given file; if it's .kmall but contains no MWC, try sibling .kmwcd."""
    p = Path(infile)
    if not p.exists():
        raise FileNotFoundError(f"Finner ikke fil: {p}")
    K = KMALL.kmall(str(p))
    K.index_file()

    # robust MWC mask
    types = K.Index["MessageType"]
    mask = (types == b'#MWC') | (types == '#MWC') | (types.astype(str).str.contains('MWC', na=False))
    MWCIndex = K.Index[mask]

    # if none, and the path is .kmall, try a .kmwcd with same stem
    if len(MWCIndex) == 0 and p.suffix.lower() == ".kmall":
        alt = p.with_suffix(".kmwcd")
        if alt.exists():
            K = KMALL.kmall(str(alt))
            K.index_file()
            types = K.Index["MessageType"]
            mask = (types == b'#MWC') | (types == '#MWC') | (types.astype(str).str.contains('MWC', na=False))
            MWCIndex = K.Index[mask]
            return K, MWCIndex, str(alt)

    return K, MWCIndex, str(p)

def _read_one_mwc(K, index_row):
    K.OpenFiletoRead()
    K.FID.seek(index_row["ByteOffset"], 0)
    return K.read_EMdgmMWC()

def get_wcd_and_meta(infile: str, ping: int):
    """
    Read one ping (1-based) from a .kmall *or* sibling .kmwcd.
    Returns:
      WCD_dB: (numBeams, numSamples) float array in dB (padded with -100)
      meta:   dict with useful metadata
    """
    K, MWCIndex, used_file = _open_kmall_or_kmwcd(infile)

    if len(MWCIndex) == 0:
        # show what types exist to debug
        uniq = list(map(str, K.Index["MessageType"].unique()))
        raise RuntimeError(f"Fant ingen MWC i {used_file}. MessageType unike verdier: {uniq}")

    i0 = ping - 1
    if not (0 <= i0 < len(MWCIndex)):
        raise IndexError(f"Ping {ping} finnes ikke (har {len(MWCIndex)} MWC-datagram).")

    mwc = _read_one_mwc(K, MWCIndex.iloc[i0])

    # ... i kmall_reader.py (i get_wcd_and_meta)
    beam_amp = mwc['beamData']['sampleAmplitude05dB_p']   # list of lists
    angles_deg = np.asarray(mwc['beamData']['beamPointAngReVertical_deg'], dtype=float)
    numBeams = mwc['rxInfo']['numBeams']
    sample_freq = mwc['rxInfo']['sampleFreq_Hz']
    sound_speed = mwc['rxInfo']['soundVelocity_mPerSec']

    # range-steg per prøve (én vei): dr = c/(2*fs)
    dr = float(sound_speed) / (2.0 * float(sample_freq))

    beam_amp = beam_amp[0:numBeams-1][:]
    max_len = max(len(row) for row in beam_amp)
    WCD_dB = np.full((numBeams, max_len), -100.0, dtype=float)
    for b, row in enumerate(beam_amp):
        r = np.asarray(row, dtype=float)
        WCD_dB[b, :len(r)] = r

    meta = dict(
        file=used_file,
        ping_number=ping,
        numBeams=numBeams,
        numSamples=WCD_dB.shape[1],
        sampleFreq_Hz=sample_freq,
        soundVelocity_mPerSec=sound_speed,
        beam_angles_deg=mwc['beamData']['beamPointAngReVertical_deg'],
        timestamp=mwc['header'].get('dgdatetime', None)
    )
    return WCD_dB, meta, angles_deg, dr
