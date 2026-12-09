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

start = html.index("<style>")
end = html.index("</style>", start)

css = html[start:end]

css = css.replace(
    "font-family:Arial,sans-serif",
    "font-family:'Space Grotesk',Arial,sans-serif"
)

css = css.replace(
    ".mono{color:#999}",
    ".mono{color:#999;font-family:'DM Mono',monospace;font-size:11px;letter-spacing:1px}"
)

css = css.replace(
    ".eyebrow{color:#999}",
    ".eyebrow{color:#999;font-family:'DM Mono',monospace;font-size:11px;letter-spacing:1px}"
)

css = css.replace(
    ".confidence,.mono,.eyebrow{color:#999}",
    ".confidence,.mono,.eyebrow{color:#999;font-family:'DM Mono',monospace;font-size:11px;letter-spacing:1px}"
)

css = css.replace(
    ".console{background:",
    ".console{font-family:'DM Mono',monospace;background:"
)

html = html[:start] + css + html[end:]

lines = source.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ["PAGE = " + repr(html) + "\n"]
updated = "".join(lines)

ast.parse(updated)
p.write_text(updated, encoding="utf-8")

print("Restored Space Grotesk and DM Mono typography.")
