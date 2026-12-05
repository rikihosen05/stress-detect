.PHONY: test synthetic eeg-experiments clean

test:
	python -m pytest -q

synthetic:
	python scripts/generate_synthetic.py

eeg-experiments:
	python scripts/run_eeg_experiments.py --synthetic

clean:
	python -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '__pycache__']]"
