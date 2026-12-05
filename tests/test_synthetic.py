from src.utils.synthetic import generate_synthetic_dataset


def test_synthetic_generator_shapes_and_reproducibility(tmp_path):
    a = generate_synthetic_dataset(tmp_path, subjects=3, trials_per_subject=3, seed=7)
    b = generate_synthetic_dataset(tmp_path, subjects=3, trials_per_subject=3, seed=7)
    assert a[0].shape == (9, 32, 1024)
    assert a[3].shape == (9, 12)
    assert (a[0] == b[0]).all()
