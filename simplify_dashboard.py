from pathlib import Path
import ast

p = Path("src/app/three_model_dashboard.py")
source = p.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

node = next(
    n for n in tree.body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "PAGE" for t in n.targets)
)

html = ast.literal_eval(node.value)

start = html.index("<style>")
end = html.index("</style>", start) + len("</style>")

css = """<style>
*{box-sizing:border-box}
body{margin:0;background:#0b0b0b;color:#eee;font-family:Arial,sans-serif}
header{background:#111;color:#fff;border-bottom:1px solid #303030;padding:14px 4%;display:flex;align-items:center;justify-content:space-between}
.brand{font-size:18px;font-weight:700}
.brand span{display:none}
main{max-width:1100px;margin:auto;padding:24px 4%}
h1{font-size:25px;letter-spacing:0;margin:0 0 12px}
h1 span{color:#b9e875}
h2,h3{color:#f5f5f5}
p{color:#aaa;line-height:1.5}
.hero{margin:0 0 20px;display:block}
.hero h1{font-size:25px;letter-spacing:0}
.hero p{display:none}
.note{display:none}
.section{margin:25px 0 12px;padding-bottom:10px;border-bottom:1px solid #303030;display:flex;justify-content:space-between}
.section h2{font-size:15px;margin:0}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card,.comparison,.control{background:#171717;color:#eee;border:1px solid #303030;border-radius:8px;padding:18px;box-shadow:none}
.card{min-height:140px}
.card h3{font-size:17px}
.tag{display:inline-block;background:#252d1b;color:#b9e875;border-radius:4px;padding:5px 8px;font-size:10px}
.prediction{font-size:22px;font-weight:700;color:#fff}
.confidence,.mono,.eyebrow{color:#999}
.comparison{background:#191919}
.comparison h2{font-size:20px}
.control{display:flex;justify-content:space-between;align-items:center;gap:18px}
button{background:#b9e875;color:#111;border:0;border-radius:6px;padding:12px 18px;font-weight:bold;cursor:pointer}
button:disabled{opacity:.5}
.console{background:#050505;color:#ccc;border:1px solid #303030;border-radius:8px;padding:16px;white-space:pre-wrap;max-height:260px;overflow:auto}
footer{margin-top:30px;border-top:1px solid #303030;padding-top:14px;color:#888}
@media(max-width:720px){.cards{grid-template-columns:1fr}.control{align-items:flex-start;flex-direction:column}}
</style>"""

html = html[:start] + css + html[end:]

lines = source.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ["PAGE = " + repr(html) + "\n"]
updated = "".join(lines)

ast.parse(updated)
p.write_text(updated, encoding="utf-8")
print("Dashboard simplified. Monitoring functionality and JavaScript preserved.")
