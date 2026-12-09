from pathlib import Path

template = Path("src/app/templates/index.html")
html = template.read_text(encoding="utf-8")

tag = '<script src="{{ url_for(\'static\', filename=\'js/sam40_eeg_demo.js\') }}"></script>'

if "sam40_eeg_demo.js" not in html:
    if "</body>" not in html.lower():
        raise SystemExit("Could not find </body> in index.html; JavaScript was created but not included.")
    import re
    html = re.sub(r"</body\s*>", tag + "\n</body>", html, count=1, flags=re.I)
    template.write_text(html, encoding="utf-8")

print("Dashboard JavaScript included.")
