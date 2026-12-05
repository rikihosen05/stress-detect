import pickle
import numpy as np
import pytest
from src.eeg.loader import load_deap_subject


def test_loader_reads_standard_pickle(tmp_path):
    path = tmp_path / "s01.dat"
    payload = {"data": np.zeros((40, 40, 8064), dtype=np.float32),
               "labels": np.ones((40, 4), dtype=np.float32)}
    with path.open("wb") as stream:
        pickle.dump(payload, stream)
    eeg, ratings = load_deap_subject(tmp_path, 1)
    assert eeg.shape == (40, 32, 8064)
    assert ratings.shape == (40, 4)


def test_loader_missing_file_has_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="accepting its EULA"):
        load_deap_subject(tmp_path, 1)
