from pathlib import Path
import re

app_file = Path("src/app/__init__.py")
source = app_file.read_text(encoding="utf-8-sig")

if "from src.eeg.api import eeg_api" not in source:
    source = source.replace(
        "def create_app",
        "from src.eeg.api import eeg_api\n\n\ndef create_app",
        1
    )

if "app.register_blueprint(eeg_api)" not in source:
    pattern = r"(app\s*=\s*Flask\([^\n]+\))"
    match = re.search(pattern, source)
    if not match:
        raise RuntimeError(
            "Could not safely locate Flask app creation in src/app/__init__.py. "
            "No automatic registration was applied."
        )
    insertion = match.group(1) + "\n    app.register_blueprint(eeg_api)"
    source = source[:match.start()] + insertion + source[match.end():]

app_file.write_text(source, encoding="utf-8")
print("EEG API blueprint registered in src/app/__init__.py")
