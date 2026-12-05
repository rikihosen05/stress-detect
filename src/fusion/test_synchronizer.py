from src.fusion.synchronizer import MultimodalSynchronizer


def main():
    synchronizer = MultimodalSynchronizer(tolerance_seconds=1.0)

    # Simulated facial and voice measurements
    facial_features = {
        "ear_mean": 0.28,
        "mar": 0.12,
        "head_movement": 0.03
    }

    voice_features = {
        "pitch_mean": 145.5,
        "rms_mean": 0.015,
        "zcr_mean": 0.08,
        "voiced_ratio": 0.75
    }

    # Add measurements with timestamps 0.4 seconds apart
    synchronizer.add_face(facial_features, timestamp=10.0)
    synchronizer.add_voice(voice_features, timestamp=10.4)

    result = synchronizer.get_synchronized()

    if result is not None:
        print("\nSynchronization successful!")
        print("Time difference:", result["time_difference"])
        print("\nCombined measurements:")
        print(result)
    else:
        print("Synchronization failed!")

    # Check that the same pair is not emitted twice
    repeated_result = synchronizer.get_synchronized()

    assert repeated_result is None
    print("\nDuplicate-pair check: PASSED")

    # Check that measurements outside the tolerance are rejected
    synchronizer.add_face(facial_features, timestamp=20.0)
    synchronizer.add_voice(voice_features, timestamp=22.0)

    rejected_result = synchronizer.get_synchronized()

    assert rejected_result is None
    print("Time-tolerance check: PASSED")

    print("\nAll synchronizer tests completed successfully.")


if __name__ == "__main__":
    main()