import pickle

import numpy as np
import pytest
from scipy import sparse

from app.services.model_file import load_model, save_model


def test_arrays_are_read_from_the_file(tmp_path):
    x = sparse.random(50, 80, 0.2, format="csr", random_state=0, dtype=np.float32)
    artifact = {"a": np.arange(1000.0), "x": x, "columns": np.asfortranarray(np.eye(30)), "words": ["α", "b"], "empty": np.zeros(0)}
    save_model(tmp_path / "new" / "m.pkl", artifact)
    back = load_model(tmp_path / "new" / "m.pkl")
    np.testing.assert_array_equal(back["a"], artifact["a"])
    np.testing.assert_array_equal(back["columns"], artifact["columns"])
    assert (back["x"] != x).nnz == 0 and back["words"] == ["α", "b"] and len(back["empty"]) == 0
    with pytest.raises(ValueError):
        back["a"][0] = 1  # shared with the other processes


def test_a_new_file_leaves_a_loaded_model_alone(tmp_path):
    save_model(tmp_path / "m.pkl", np.zeros(5000))
    old = load_model(tmp_path / "m.pkl")
    save_model(tmp_path / "m.pkl", np.ones(5))
    assert old.sum() == 0 and load_model(tmp_path / "m.pkl").sum() == 5


def test_reads_plain_pickles(tmp_path):
    (tmp_path / "m.pkl").write_bytes(pickle.dumps({"a": 1}))
    assert load_model(tmp_path / "m.pkl") == {"a": 1}
