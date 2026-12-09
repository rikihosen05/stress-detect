from pathlib import Path
import ast
import re

p = Path("src/app/three_model_dashboard.py")
s = p.read_text(encoding="utf-8")
tree = ast.parse(s)

target = next(
    (n for n in tree.body if isinstance(n, ast.Assign)
     and any(isinstance(t, ast.Name) and t.id == "PAGE" for t in n.targets)),
    None
)

if target is None:
    raise SystemExit("PAGE variable not found. Dashboard file was not modified.")

page = ast.literal_eval(target.value)

dark_css = """
<style>
*{box-sizing:border-box}
body{background:#0b0b0b!important;color:#eee!important;font-family:Arial,sans-serif!important}
header,nav{background:#101010!important;border-color:#292929!important}
main{max-width:1150px;margin:auto;padding:30px 5%}
h1,h2,h3,strong{color:#f5f5f5!important}
p{color:#b8b8b8}
.card,.note,.comparison,.control,section article{
 background:#171717!important;color:#eee!important;
 border:1px solid #303030!important;border-radius:9px!important;
 box-shadow:none!important;padding:20px
}
button,.start{
 background:#c6f36b!important;color:#111!important;
 border:0!important;border-radius:6px!important;
 padding:13px 20px!important;font-weight:bold!important
}
button:disabled{opacity:.5}
.tag{background:#252d1b!important;color:#c6f36b!important}
.console{
 background:#050505!important;color:#ccc!important;
 border:1px solid #303030!important;border-radius:8px!important;
 padding:16px!important
}
footer,.section{border-color:#303030!important;color:#999!important}
.prediction{color:#f5f5f5!important}
.confidence,.mono,.eyebrow{color:#999!important}
@media(max-width:720px){
 .cards{grid-template-columns:1fr!important}
 .hero{grid-template-columns:1fr!important}
}
</style>
"""

page = re.sub(r"<style\b[^>]*>.*?</style>", "", page, flags=re.S | re.I)
page = page.replace("</head>", dark_css + "\n</head>", 1)

if "</head>" not in page:
    raise SystemExit("HTML head tag not found. Dashboard file was not modified.")

lines = s.splitlines(keepends=True)
lines[target.lineno-1:target.end_lineno] = ["PAGE = " + repr(page) + "\n"]
p.write_text("".join(lines), encoding="utf-8")

print("SUCCESS: Black theme inserted.")
