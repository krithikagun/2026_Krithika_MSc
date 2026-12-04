from pathlib import Path
import sys


sys.path.insert(0, str((Path(__file__).resolve().parent / "kmall-master").resolve()))

import KMALL

def _open_kmall_or_kmwcd(infile: str):
    p = Path(infile)
    if not p.exists():
        raise FileNotFoundError(f"Finner ikke fil: {p}")
    K = KMALL.kmall(str(p))
    K.index_file()

    types = K.Index["MessageType"]
    mask = (types == b'#MWC') | (types == '#MWC') | (types.astype(str).str.contains('MWC', na=False))
    MWCIndex = K.Index[mask]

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
