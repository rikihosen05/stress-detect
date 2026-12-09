import ast
from pathlib import Path

p = Path("src/app/three_model_dashboard.py")
source = p.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

node = next(
    n for n in tree.body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "PAGE" for t in n.targets)
)

html = ast.literal_eval(node.value)

print("CURRENT DASHBOARD CONTENT:")
print(html[html.find("<body"):html.find("</body>") + 7])
