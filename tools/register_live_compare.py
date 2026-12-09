from pathlib import Path
import re

path = Path("src/app/templates/index.html")
html = path.read_text(encoding="utf-8")

tag = '<script src="{{ url_for(\'static\', filename=\'js/sam40_live_compare.js\') }}"></script>'

if "sam40_live_compare.js" not in html:
    html, count = re.subn(r"</body\s*>", tag + "\n</body>", html, count=1, flags=re.I)
    if count == 0:
        raise SystemExit("Could not locate closing body tag.")
    path.write_text(html, encoding="utf-8")

print("Live comparison script registered.")
