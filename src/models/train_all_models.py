from pathlib import Path
import subprocess
import sys
import json
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
PYTHON = sys.executable

LOG_DIR = ROOT / "results/training_all"
LOG_DIR.mkdir(parents=True, exist_ok=True)

results = []

def run_step(name, command):
    print("\n" + "=" * 75)
    print("TRAINING:", name)
    print("=" * 75)

    started = time.time()

    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace"
        )

        output = result.stdout or ""
        print(output)

        log_file = LOG_DIR / (name.lower().replace(" ", "_") + ".log")
        log_file.write_text(output, encoding="utf-8")

        status = "SUCCESS" if result.returncode == 0 else "FAILED"

        results.append({
            "model": name,
            "status": status,
            "exit_code": result.returncode,
            "duration_seconds": round(time.time() - started, 2),
            "log": str(log_file.relative_to(ROOT))
        })

    except Exception as exc:
        traceback.print_exc()
        results.append({
            "model": name,
            "status": "FAILED",
            "error": str(exc)
        })


# 1. FACIAL CNN: MAS
run_step(
    "MAS Facial CNN",
    [PYTHON, "src/models/train_mas_facial_cnn.py"]
)


# 2. VOICE CNN: CoLiVe
run_step(
    "CoLiVe Voice CNN",
    [
        PYTHON, "-c",
        "from src.models.train_external_modalities import train_voice; "
        "train_voice()"
    ]
)


# 3. EEG FEATURE-BASED MODEL
run_step(
    "SAM40 EEG Feature Model",
    [PYTHON, "src/models/train_eeg_feature_baselines.py"]
)


# 4. EEG CNN
run_step(
    "SAM40 EEG CNN",
    [PYTHON, "src/models/train_sam40_cnn_v2.py"]
)


# 5. MULTIMODAL CNN
run_step(
    "Multimodal Facial Voice CNN",
    [PYTHON, "src/models/train_multimodal_cnn.py"]
)


# Save final report
report = {
    "project": "Multimodal AI-Based Stress Detection System",
    "training_completed": time.strftime("%Y-%m-%d %H:%M:%S"),
    "models": results,
    "successful": sum(x["status"] == "SUCCESS" for x in results),
    "failed": sum(x["status"] == "FAILED" for x in results)
}

report_path = LOG_DIR / "ALL_TRAINING_RESULTS.json"
report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n" + "=" * 75)
print("COMPLETE TRAINING SUMMARY")
print("=" * 75)

for item in results:
    print(
        f"{item['model']:<35} "
        f"{item['status']}"
    )

print("\nSuccessful:", report["successful"])
print("Failed:", report["failed"])
print("Report:", report_path)

