from pathlib import Path
import re

roots = [Path("src/app"), Path("src/facial"), Path("src/voice"), Path("src/fusion"), Path("src/realtime")]

terms = re.compile(
    r"socketio\.emit|emit\(|stress_prediction|final_prediction|"
    r"facial_prediction|voice_prediction|fusion|predict.*stress|"
    r"stress.*predict|socket\.on|start_monitoring",
    re.I
)

print("\n========== LIVE FACIAL / VOICE INTEGRATION POINTS ==========\n")

for root in roots:
    if not root.exists():
        continue
    for file in root.rglob("*"):
        if file.suffix not in {".py", ".js", ".html"}:
            continue
        try:
            lines = file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue

        matches = [(i, line.strip()) for i, line in enumerate(lines, 1) if terms.search(line)]
        if matches:
            print(f"\n--- {file} ---")
            for number, line in matches[:18]:
                print(f"{number}: {line[:220]}")
