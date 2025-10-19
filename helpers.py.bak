import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
from datetime import datetime

EMBEDDING_COL = "embedding"


def ensure_excel_exists(path):
    path = Path(path)
    if not path.exists():
        df = pd.DataFrame(columns=["name", EMBEDDING_COL, "timestamp", "thumb"])
        df.to_excel(path, index=False)


def load_faces(path):
    ensure_excel_exists(path)
    return pd.read_excel(path)


def save_face(name, embedding, base_dir, path):
    """Save embedding and create a thumbnail file if provided in embedding extras.
    embedding: numpy array
    base_dir: Path where thumbnails will be stored
    path: path to excel file
    Returns row index of saved record
    """
    ensure_excel_exists(path)
    path = Path(path)
    base_dir = Path(base_dir)
    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.DataFrame(columns=["name", EMBEDDING_COL, "timestamp", "thumb"])

    # create thumbnails dir
    thumbs_dir = base_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    row = {
        "name": name,
        EMBEDDING_COL: json.dumps(np.asarray(embedding).tolist()),
        "timestamp": datetime.now().isoformat(),
        "thumb": "",  # placeholder for future thumbnail path
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    tmp = path.with_suffix(".tmp.xlsx")
    df.to_excel(tmp, index=False)
    tmp.replace(path)
    return len(df) - 1


def embeddings_from_df(df):
    out = []
    for i, r in df.iterrows():
        try:
            emb = np.array(json.loads(r[EMBEDDING_COL]))
            out.append((r["name"], emb, r.get("timestamp", ""), r.get("thumb", "")))
        except Exception:
            continue
    return out


def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
