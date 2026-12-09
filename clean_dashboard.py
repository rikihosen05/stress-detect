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

replacements = {
    '<div class="brand">STRESS<span>LAB</span></div>': '<div class="brand">Stress Detection</div>',
    '<div class="eyebrow">MULTIMODAL AI / REAL-TIME ANALYSIS</div>': '',
    '<section class="hero">\n<div><h1>UNDERSTAND<br>YOUR <span>STATE.</span></h1></div>\n<div class="note"><div class="mono">SYSTEM OVERVIEW / 001</div><p>Three independent CNN models analyze facial expressions, vocal patterns and prerecorded EEG data.</p><div class="mono">FACIAL + VOICE: LIVE INPUT<br>EEG: DATASET MODEL</div></div>\n</section>': '',
    '<div class="section"><h2>01 / MODEL OUTPUTS</h2><span class="mono">THREE CNN MODELS</span></div>': '<div class="section"><h2>Model Outputs</h2></div>',
    '<div class="section"><h2>02 / MULTIMODAL COMPARISON</h2><span class="mono">LIVE VS EEG</span></div>': '<div class="section"><h2>Multimodal Comparison</h2></div>',
    '<div class="section"><h2>03 / SYSTEM CONTROL</h2><span class="mono">WEBCAM + MICROPHONE</span></div>': '<div class="section"><h2>Monitoring</h2></div>',
    '<div class="section"><h2>04 / INFERENCE CONSOLE</h2><span class="mono">PROCESS LOG</span></div>': '<div class="section"><h2>Inference Console</h2></div>',
    '<div><h2>Start live monitoring</h2><p>Capture webcam and microphone input, then run all three models.</p></div>': '<div><h2>Live Monitoring</h2><p>Webcam and microphone input</p></div>',
    '<footer><span>STRESSLAB / MULTIMODAL AI STRESS DETECTION</span><span>EXPERIMENTAL RESEARCH PROTOTYPE</span></footer>': ''
}

for old, new in replacements.items():
    if old not in html:
        print("Not found (already changed or different):", old[:65])
    html = html.replace(old, new)

lines = source.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ["PAGE = " + repr(html) + "\n"]
updated = "".join(lines)

ast.parse(updated)
p.write_text(updated, encoding="utf-8")

print("Updated dashboard content. Existing CSS, fonts and JavaScript preserved.")
