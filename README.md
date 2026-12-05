# Multimodal AI-Based Stress Detection System

A research prototype for three-class stress classification: No Stress, Low Stress and High Stress.

## Components
- Facial analysis using webcam input.
- Voice analysis using microphone input.
- EEG preprocessing, feature extraction, training and evaluation.
- Multimodal feature synchronization and fusion.
- Web dashboard and monitoring session management.

Live facial and voice monitoring uses webcam and microphone input. EEG is a separate data-driven component; live EEG acquisition requires compatible hardware.

## Installation

Requires Python 3.10–3.12 (Python 3.11 recommended).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Project structure
- src/app: Web application and dashboard.
- src/facial: Facial analysis.
- src/voice: Voice processing.
- src/eeg: EEG processing.
- src/fusion: Multimodal processing.
- src/models: Model architectures and training scripts.
- src/data: Dataset preparation.
- tests: Automated tests.
- results: Selected evaluation outputs.

## Datasets and models
Dataset files, participant recordings, processed datasets and trained model checkpoints are excluded. Obtain datasets independently and follow their licenses. Train required checkpoints using the supplied scripts or obtain them from an authorized source. Some features require these files before they can run.

## Disclaimer
This is an academic research prototype, not a medical diagnostic tool. Model predictions are not clinical assessments.
