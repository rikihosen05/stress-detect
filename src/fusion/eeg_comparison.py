VALID_CLASSES = {"No Stress", "Low Stress", "High Stress"}

def compare_predictions(live_prediction, eeg_prediction):
    live = str(live_prediction).strip()
    eeg = str(eeg_prediction).strip()

    if live not in VALID_CLASSES:
        raise ValueError(f"Invalid live prediction: {live}")
    if eeg not in VALID_CLASSES:
        raise ValueError(f"Invalid EEG prediction: {eeg}")

    agreement = live == eeg

    return {
        "success": True,
        "live_prediction": live,
        "eeg_prediction": eeg,
        "agreement": agreement,
        "status": "AGREE" if agreement else "DIFFER",
        "message": (
            "Live facial + voice prediction agrees with the EEG prediction."
            if agreement else
            "The live facial + voice prediction differs from the EEG prediction. Both results are preserved."
        ),
        "clinical_diagnosis": False
    }
