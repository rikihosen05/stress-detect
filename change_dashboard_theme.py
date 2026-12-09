from pathlib import Path
import ast
import re

path = Path("src/app/three_model_dashboard.py")
source = path.read_text(encoding="utf-8")
tree = ast.parse(source)

node = next(
    n for n in tree.body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "PAGE" for t in n.targets)
)

html = ast.literal_eval(node.value)

style = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=DM+Mono&display=swap');

:root {
  --bg:#090909;
  --panel:#151515;
  --panel2:#1c1c1c;
  --text:#f5f5f5;
  --muted:#999;
  --line:#303030;
  --accent:#c6f36b;
}

* {box-sizing:border-box}

body {
  margin:0;
  background:var(--bg);
  color:var(--text);
  font-family:Inter,sans-serif;
}

header {
  padding:20px 5%;
  border-bottom:1px solid var(--line);
  display:flex;
  justify-content:space-between;
  align-items:center;
}

.brand {font-size:22px;font-weight:800;letter-spacing:-1px}
.brand span {color:var(--accent)}

main {max-width:1150px;margin:auto;padding:38px 5% 60px}

.eyebrow,.mono {
  font-family:'DM Mono',monospace;
  font-size:11px;
  letter-spacing:1px;
  color:var(--muted);
}

.hero {
  display:grid;
  grid-template-columns:1.3fr 1fr;
  gap:24px;
  margin:30px 0;
  align-items:center;
}

h1 {
  font-size:clamp(42px,6vw,72px);
  line-height:1;
  letter-spacing:-4px;
  margin:0;
}

h1 span {color:var(--accent)}

.note,.card,.comparison,.control {
  background:var(--panel);
  border:1px solid var(--line);
  border-radius:10px;
  padding:22px;
}

.note p {line-height:1.6;color:#ccc}

.section {
  margin:35px 0 16px;
  padding-bottom:12px;
  border-bottom:1px solid var(--line);
  display:flex;
  justify-content:space-between;
  align-items:center;
}

.section h2 {font-size:15px;margin:0;font-weight:700}

.cards {
  display:grid;
  grid-template-columns:repeat(3,1fr);
  gap:15px;
}

.card {min-height:165px}
.tag {
  display:inline-block;
  color:var(--accent);
  background:#252d1b;
  border-radius:4px;
  padding:5px 8px;
  font:10px 'DM Mono';
}

.card h3 {font-size:18px;margin:23px 0 9px}
.prediction {font-size:23px;font-weight:700}
.confidence {font:11px 'DM Mono';color:var(--muted);margin-top:9px}

.comparison {background:var(--panel2)}
.comparison h2 {font-size:23px;margin:12px 0}
.comparison p {color:#bbb;line-height:1.5}

.control {
  display:flex;
  justify-content:space-between;
  align-items:center;
  gap:20px;
}

.control h2 {font-size:19px;margin:0 0 8px}
.control p {font-size:13px;color:var(--muted)}

button {
  background:var(--accent);
  color:#111;
  border:0;
  border-radius:6px;
  padding:14px 20px;
  font-weight:800;
  cursor:pointer;
}

button:disabled {opacity:.55;cursor:wait}

.console {
  background:#050505;
  color:#ccc;
  border:1px solid var(--line);
  border-radius:8px;
  padding:18px;
  white-space:pre-wrap;
  max-height:280px;
  overflow:auto;
  font:12px/1.8 'DM Mono',monospace;
}

footer {
  margin-top:40px;
  border-top:1px solid var(--line);
  padding-top:17px;
  display:flex;
  justify-content:space-between;
  gap:12px;
  color:var(--muted);
  font:10px 'DM Mono',monospace;
}

@media(max-width:720px) {
  .hero,.cards {grid-template-columns:1fr}
  .control {align-items:flex-start;flex-direction:column}
  h1 {letter-spacing:-2px}
  footer {flex-direction:column}
}
</style>
"""

html, count = re.subn(
    r"<style>.*?</style>",
    lambda _: style,
    html,
    count=1,
    flags=re.S
)

if count != 1:
    raise SystemExit("Could not find the dashboard CSS. No changes made.")

lines = source.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ["PAGE = " + repr(html) + "\n"]

path.write_text("".join(lines), encoding="utf-8")
print("SUCCESS: Simplified black theme applied.")
