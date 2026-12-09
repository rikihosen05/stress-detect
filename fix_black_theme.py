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
body{margin:0;background:#0b0b0b!important;color:#eee!important;font-family:Arial,sans-serif!important}
header{background:#101010!important;color:#fff!important;border-bottom:1px solid #303030!important;padding:20px 5%;display:flex;justify-content:space-between}
.brand{font-size:22px;font-weight:800}
.brand span{color:#b9e875;background:transparent!important}
main{max-width:1150px;margin:auto;padding:35px 5%}
h1{font-size:clamp(42px,6vw,72px);line-height:1.05;letter-spacing:-3px}
h1 span{color:#b9e875;background:transparent!important}
h2,h3{color:#f5f5f5!important}
p{color:#aaa!important;line-height:1.6}
.hero{display:grid;grid-template-columns:1.3fr 1fr;gap:22px;margin:30px 0}
.note,.card,.comparison,.control{background:#171717!important;color:#eee!important;border:1px solid #303030!important;border-radius:9px!important;box-shadow:none!important;padding:22px}
.section{margin:32px 0 15px;padding-bottom:12px;border-bottom:1px solid #303030;display:flex;justify-content:space-between}
.section h2{font-size:15px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}
.card{min-height:165px}
.card h3{margin-top:22px;font-size:19px}
.tag{display:inline-block;background:#252d1b!important;color:#b9e875!important;border:0!important;border-radius:4px;padding:5px 8px;font-size:10px}
.prediction{font-size:23px;font-weight:700;color:#fff!important}
.confidence,.mono,.eyebrow{color:#999!important}
.comparison{background:#191919!important}
.comparison h2{font-size:23px}
.control{display:flex;justify-content:space-between;align-items:center;gap:20px}
button{background:#b9e875!important;color:#111!important;border:0!important;border-radius:6px!important;padding:14px 20px!important;font-weight:bold!important;cursor:pointer}
button:disabled{opacity:.5}
.console{background:#050505!important;color:#ccc!important;border:1px solid #303030!important;border-radius:8px;padding:18px;white-space:pre-wrap;max-height:280px;overflow:auto}
footer{margin-top:40px;border-top:1px solid #303030;padding-top:17px;color:#888!important;display:flex;justify-content:space-between}
@media(max-width:720px){.hero,.cards{grid-template-columns:1fr}.control{align-items:flex-start;flex-direction:column}footer{flex-direction:column;gap:10px}}
</style>"""

html = html[:start] + css + html[end:]

lines = source.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ["PAGE = " + repr(html) + "\n"]
updated = "".join(lines)

ast.parse(updated)
p.write_text(updated, encoding="utf-8")

print("SUCCESS: Black theme applied.")
print("Black background:", "#0b0b0b" in updated)
print("Green accent:", "#b9e875" in updated)
print("Original monitoring JavaScript preserved:", "startMonitoring()" in updated)
