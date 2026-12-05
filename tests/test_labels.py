import numpy as np
from src.utils.config import load_config
from src.utils.labels import derive_stress_labels, class_balance


def test_proxy_label_rules_and_balance():
    cfg = load_config()
    ratings = np.array([[6, 3, 5, 5], [4.5, 5, 5, 5], [3, 7, 5, 5]], dtype=float)
    labels = derive_stress_labels(ratings, cfg)
    assert labels.tolist() == [0, 1, 2]
    assert class_balance(labels) == {"No Stress": 1, "Low Stress": 1, "High Stress": 1}
