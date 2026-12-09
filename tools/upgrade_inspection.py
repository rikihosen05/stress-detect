import json, re
from pathlib import Path

root = Path.cwd()
report = {"frontend": [], "application": [], "training": [], "datasets": [], "model_metrics": [], "routes": []}

def read_file(p, limit=12000):
    try:
        return p.read_text(encoding="utf-8", errors="replace")[:limit]
    except Exception as e:
        return f"READ ERROR: {e}"

for base in ("src/app", "templates", "static"):
    folder = root / base
    if folder.exists():
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".html", ".css", ".js", ".py", ".json"):
                item = {"file": str(p.relative_to(root)), "bytes": p.stat().st_size}
                if p.suffix.lower() in (".html", ".css", ".js"):
                    item["source"] = read_file(p, 16000)
                    report["frontend"].append(item)
                elif base == "src/app":
                    item["source"] = read_file(p, 12000)
                    report["application"].append(item)

for base in ("src/models", "src/facial", "src/voice", "src/eeg", "src/fusion"):
    folder = root / base
    if folder.exists():
        for p in folder.rglob("*.py"):
            if re.search(r"train|eval|predict|model|feature|fusion", p.name, re.I):
                report["training"].append({
                    "file": str(p.relative_to(root)),
                    "source": read_file(p, 14000)
                })

for p in (root / "data/processed").rglob("*"):
    if p.is_file() and p.suffix.lower() in (".csv", ".json", ".txt"):
        report["datasets"].append({"file": str(p.relative_to(root)), "bytes": p.stat().st_size})

for p in (root / "models").rglob("*.pth"):
    report["model_metrics"].append({"file": str(p.relative_to(root)), "bytes": p.stat().st_size})

try:
    from src.app import create_app
    app = create_app()
    report["routes"] = [
        {"path": str(r), "methods": sorted(m for m in r.methods if m not in ("HEAD", "OPTIONS"))}
        for r in app.url_map.iter_rules()
    ]
except Exception as e:
    report["routes_error"] = str(e)

out = root / "UPGRADE_INSPECTION.json"
out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

print("Inspection report:", out)
print("Frontend files:", len(report["frontend"]))
print("Application files:", len(report["application"]))
print("Training/evaluation scripts:", len(report["training"]))
print("Dataset report files:", len(report["datasets"]))
print("Model checkpoints:", len(report["model_metrics"]))
print("Application routes:", len(report["routes"]))
print("\nFRONTEND FILES")
for x in report["frontend"]:
    print(x["file"], "-", x["bytes"], "bytes")
print("\nAPPLICATION ROUTES")
for x in report["routes"]:
    print(x)
