import pandas as pd
import numpy as np

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPOSITORY = (
    Path.home() / "Downloads" / "VoiceStressDistress"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed" / "colive_voice"
)

OUTPUT_FILE = OUTPUT_DIR / "colive_voice_merged.csv"

DOMAINS = [
    "prosody",
    "phonation",
    "articulation",
    "phonological"
]

STRESS_MAPPING = {
    0: 0,
    1: 1,
    2: 1,
    3: 2,
    4: 2
}

CLASS_NAMES = {
    0: "No Stress",
    1: "Low Stress",
    2: "High Stress"
}


def load_participant_data(sex):

    metadata_file = REPOSITORY / f"metadata_{sex}.pkl"

    if not metadata_file.exists():
        raise FileNotFoundError(metadata_file)

    metadata = pd.read_pickle(metadata_file)

    if metadata["participant_id"].duplicated().any():
        raise ValueError(
            f"Duplicate participants in {metadata_file}"
        )

    result = metadata.copy()

    result["sex"] = sex

    result["participant_key"] = (
        sex.upper() + "_" +
        result["participant_id"].astype(str)
    )

    original_count = len(result)

    for domain in DOMAINS:

        feature_file = (
            REPOSITORY /
            f"{domain}_1_{sex}.pkl"
        )

        if not feature_file.exists():
            raise FileNotFoundError(feature_file)

        features = pd.read_pickle(feature_file)

        if features["participant_id"].duplicated().any():
            raise ValueError(
                f"Duplicate IDs in {feature_file}"
            )

        # Prefix feature columns to avoid name collisions.
        feature_columns = [
            column
            for column in features.columns
            if column != "participant_id"
        ]

        features = features.rename(
            columns={
                column: f"{domain}_{column}"
                for column in feature_columns
            }
        )

        result = result.merge(
            features,
            on="participant_id",
            how="inner",
            validate="one_to_one"
        )

        if len(result) != original_count:
            raise ValueError(
                f"Participants were lost during {domain} merge "
                f"for {sex}."
            )

    return result


def main():

    print("\nCOLIVE VOICE DATA PREPARATION")
    print("=" * 50)

    if not REPOSITORY.exists():
        raise FileNotFoundError(
            f"Repository not found: {REPOSITORY}"
        )

    female = load_participant_data("female")
    male = load_participant_data("male")

    dataset = pd.concat(
        [female, male],
        ignore_index=True
    )

    # Preserve original score.
    dataset["stress"] = pd.to_numeric(
        dataset["stress"],
        errors="coerce"
    )

    if dataset["stress"].isna().any():
        raise ValueError(
            "Missing or invalid original stress labels."
        )

    if not set(dataset["stress"].unique()).issubset(
        STRESS_MAPPING.keys()
    ):
        raise ValueError(
            "Unexpected stress scores detected."
        )

    # Generate project-specific class.
    dataset["stress_class"] = (
        dataset["stress"].astype(int).map(STRESS_MAPPING)
    )

    dataset["stress_class_name"] = (
        dataset["stress_class"].map(CLASS_NAMES)
    )

    # Validate merged participant records.
    if dataset["participant_key"].duplicated().any():
        raise ValueError(
            "Duplicate participant keys detected."
        )

    # Identify all acoustic feature columns.
    feature_columns = [
        column
        for domain in DOMAINS
        for column in dataset.columns
        if column.startswith(domain + "_")
    ]

    if len(feature_columns) != 337:
        raise ValueError(
            f"Expected 337 features, found {len(feature_columns)}"
        )

    # Validate numerical features.
    for column in feature_columns:
        dataset[column] = pd.to_numeric(
            dataset[column],
            errors="coerce"
        )

    invalid_counts = dataset[feature_columns].isna().sum()

    print("\nDATA QUALITY")
    print("------------")
    print("Participants:", len(dataset))
    print("Feature count:", len(feature_columns))
    print(
        "Missing feature values:",
        int(invalid_counts.sum())
    )

    if invalid_counts.sum() > 0:
        print("\nColumns with missing values:")
        print(invalid_counts[invalid_counts > 0])

    # Save complete merged dataset.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCLASS DISTRIBUTION")
    print("------------------")

    print(
        dataset["stress_class_name"].value_counts()
        .reindex(CLASS_NAMES.values(), fill_value=0)
        .to_string()
    )

    print("\nFEATURE GROUPS")
    print("--------------")

    for domain in DOMAINS:

        count = sum(
            column.startswith(domain + "_")
            for column in feature_columns
        )

        print(f"{domain}: {count}")

    print("\nOUTPUT")
    print("------")
    print("File:", OUTPUT_FILE)
    print("Shape:", dataset.shape)

    print("\nCOLIVE DATA PREPARATION COMPLETED")


if __name__ == "__main__":
    main()