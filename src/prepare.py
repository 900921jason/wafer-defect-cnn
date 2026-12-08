"""Turn the raw WM-811K pickle into a compact, resized NumPy file.

Keeps only labelled wafers (about 173k of 811k), resizes every map to
SIZE x SIZE with nearest-neighbour sampling (values stay 0 = no die,
1 = good die, 2 = failing die) and keeps the dataset's own train/test split.
"""
import sys
import numpy as np
import pandas as pd

SIZE = 64
RAW = sys.argv[1] if len(sys.argv) > 1 else "data/raw/MIR-WM811K/Python/WM811K.pkl"
OUT = "data/wm811k_64.npz"


def label_of(v):
    # Labels are stored as nested arrays such as [['Center']] or as empty arrays.
    while isinstance(v, (np.ndarray, list)):
        if len(v) == 0:
            return None
        v = v[0]
    return str(v) if v else None


def resize(m, size=SIZE):
    m = np.asarray(m)
    r = (np.arange(size) * m.shape[0] / size).astype(int)
    c = (np.arange(size) * m.shape[1] / size).astype(int)
    return m[np.ix_(r, c)].astype(np.uint8)


df = pd.read_pickle(RAW)
print(df.columns.tolist(), len(df))
df["label"] = df["failureType"].map(label_of)
df["split"] = df["trainTestLabel"].map(label_of)
df = df[df["label"].notna()].reset_index(drop=True)
print(df.groupby(["split", "label"]).size().unstack(0))

classes = sorted(df["label"].unique())
X = np.stack([resize(m) for m in df["waferMap"]])
y = df["label"].map({c: i for i, c in enumerate(classes)}).to_numpy(np.int64)
split = (df["split"] == "Training").to_numpy()
die_size = df["dieSize"].to_numpy(np.float32) if "dieSize" in df else np.zeros(len(df), np.float32)
np.savez_compressed(OUT, X=X, y=y, train=split, classes=np.array(classes), die_size=die_size)
print("saved", OUT, X.shape)
