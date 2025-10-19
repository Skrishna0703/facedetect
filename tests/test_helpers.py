import numpy as np
from helpers import cosine_similarity, embeddings_from_df
import pandas as pd
import json


def test_cosine_similarity():
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-6
    c = np.array([0.0, 1.0, 0.0])
    assert abs(cosine_similarity(a, c)) < 1e-6


def test_embeddings_from_df(tmp_path):
    df = pd.DataFrame([
        {"name": "a", "embedding": json.dumps([1,2,3]), "timestamp": "t"},
        {"name": "b", "embedding": json.dumps([0,0,0]), "timestamp": "t2"},
    ])
    res = embeddings_from_df(df)
    assert len(res) == 2
    assert res[0][0] == "a"
