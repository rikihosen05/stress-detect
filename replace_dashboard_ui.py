from pathlib import Path
import re

path = Path("src/app/three_model_dashboard.py")
source = path.read_text(encoding="utf-8")

html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>STRESSLAB | Multimodal Stress Detection</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700;800&family=DM+Mono&display=swap');
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#111;font-family:'Space Grotesk',sans-serif}
header{padding:22px 5%;border-bottom:3px solid #111;display:flex;justify-content:space-between;font-weight:800}
.brand{font-size:25px}.brand span{background:#f5e642;padding:4px 8px}
main{max-width:1200px;margin:auto;padding:45px 5%}
.eyebrow,.mono{font-family:'DM Mono',monospace;font-size:11px;letter-spacing:1px}
.hero{display:grid;grid-template-columns:1.4fr 1fr;gap:25px;margin:30px 0}
h1{font-size:clamp(48px,7vw,86px);line-height:.95;letter-spacing:-5px;margin:0}
h1 span{background:#f5e642;padding:0 8px}
.note,.card,.comparison,.control{border:3px solid #111;box-shadow:6px 6px 0 #111;padding:22px}
.note p{font-size:17px;line-height:1.5}
.section{margin:40px 0 16px;padding-bottom:12px;border-bottom:3px solid #111;display:flex;justify-content:space-between}
.section h2{font-size:19px;margin:0}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
.card{box-shadow:5px 5px 0 #111;min-height:180px}
.tag{display:inline-block;border:2px solid;padding:4px 8px;font:10px 'DM Mono'}
.card h3{margin-top:24px;font-size:22px}
.prediction{font-size:25px;font-weight:800}
.confidence{font:12px 'DM Mono';margin-top:10px;color:#555}
.comparison{background:#f5e642}
.comparison h2{font-size:28px;margin:12px 0}
.control{display:flex;justify-content:space-between;align-items:center;gap:20px}
button{background:#f5e642;border:3px solid #111;box-shadow:4px 4px 0 #111;padding:15px 22px;font-weight:800;cursor:pointer}
button:disabled{opacity:.6;cursor:wait}
.console{background:#111;color:#eee;padding:20px;white-space:pre-wrap;max-height:300px;overflow:auto;font:12px/1.8 'DM Mono'}
footer{margin-top:45px;border-top:3px solid;padding-top:18px;font:10px 'DM Mono';display:flex;justify-content:space-between}
@media(max-width:720px){.hero,.cards{grid-template-columns:1fr}.control{align-items:flex-start;flex-direction:column}h1{letter-spacing:-3px}footer{flex-direction:column;gap:10px}}
</style>
</head>
<body>
<header><div class="brand">STRESS<span>LAB</span></div><div class="mono" id="serverStatus">SYSTEM READY</div></header>
<main>
<div class="eyebrow">MULTIMODAL AI / REAL-TIME ANALYSIS</div>
<section class="hero">
<div><h1>UNDERSTAND<br>YOUR <span>STATE.</span></h1></div>
<div class="note"><div class="mono">SYSTEM OVERVIEW / 001</div><p>Three independent CNN models analyze facial expressions, vocal patterns and prerecorded EEG data.</p><div class="mono">FACIAL + VOICE: LIVE INPUT<br>EEG: DATASET MODEL</div></div>
</section>
<div class="section"><h2>01 / MODEL OUTPUTS</h2><span class="mono">THREE CNN MODELS</span></div>
<section class="cards">
<div class="card"><span class="tag">LIVE INPUT / 01</span><h3>Facial CNN</h3><div class="prediction" id="facial">Waiting...</div><div class="confidence" id="facialConf">Confidence: --</div></div>
<div class="card"><span class="tag">LIVE INPUT / 02</span><h3>Voice CNN</h3><div class="prediction" id="voice">Waiting...</div><div class="confidence" id="voiceConf">Confidence: --</div></div>
<div class="card"><span class="tag">OFFLINE / 03</span><h3>EEG CNN</h3><div class="prediction" id="eeg">Waiting...</div><div class="confidence" id="eegConf">Confidence: --</div></div>
</section>
<div class="section"><h2>02 / MULTIMODAL COMPARISON</h2><span class="mono">LIVE VS EEG</span></div>
<section class="comparison"><div class="mono">COMPARISON RESULT</div><h2 id="comparison">Awaiting analysis...</h2><p id="comparisonDetail">Start monitoring to compare live facial and voice predictions with the prerecorded EEG prediction.</p></section>
<div class="section"><h2>03 / SYSTEM CONTROL</h2><span class="mono">WEBCAM + MICROPHONE</span></div>
<section class="control"><div><h2>Start live monitoring</h2><p>Capture webcam and microphone input, then run all three models.</p></div><button id="startButton" onclick="startMonitoring()">START ANALYSIS ↗</button></section>
<div class="section"><h2>04 / INFERENCE CONSOLE</h2><span class="mono">PROCESS LOG</span></div>
<div class="console" id="console">STRESSLAB INITIALIZED. Waiting for monitoring session...</div>
<footer><span>STRESSLAB / MULTIMODAL AI STRESS DETECTION</span><span>EXPERIMENTAL RESEARCH PROTOTYPE</span></footer>
</main>
<script>
async function refreshStatus(){
 try{
  const r=await fetch('/status',{cache:'no-store'}),d=await r.json(),log=d.logs||'';
  document.getElementById('console').textContent=log||'Waiting for inference output...';
  document.getElementById('console').scrollTop=999999;
  document.getElementById('serverStatus').textContent=d.running?'ANALYSIS RUNNING':'SYSTEM READY';
  for(const [label,id,cid] of [['FACIAL CNN:','facial','facialConf'],['VOICE CNN:','voice','voiceConf'],['EEG CNN:','eeg','eegConf']]){
   const i=log.indexOf(label);
   if(i>=0){const part=log.slice(i+label.length).trimStart(),pred=part.split(/\r?\n/)[0];document.getElementById(id).textContent=pred;const m=part.match(/Confidence:\s*([\d.]+%)/);if(m)document.getElementById(cid).textContent='Confidence: '+m[1];}
  }
  if(log.includes('AGREEMENT:'))document.getElementById('comparison').textContent='MODEL AGREEMENT';
  if(log.includes('DISAGREEMENT:'))document.getElementById('comparison').textContent='MODEL DISAGREEMENT';
  const live=log.match(/Live facial\+voice:\s*([^\r\n]+)/i),eeg=log.match(/EEG:\s*([^\r\n]+)/i);
  if(live&&eeg)document.getElementById('comparisonDetail').textContent='Live facial + voice: '+live[1]+' | EEG: '+eeg[1];
  if(!d.running){const b=document.getElementById('startButton');b.disabled=false;b.textContent='START ANALYSIS ↗';}
 }catch(e){document.getElementById('serverStatus').textContent='SERVER ERROR';}
}
async function startMonitoring(){
 const b=document.getElementById('startButton');b.disabled=true;b.textContent='STARTING...';
 document.getElementById('comparison').textContent='Analysis in progress...';
 try{const r=await fetch('/start',{method:'POST'}),d=await r.json();if(!r.ok)throw Error(d.error||'Could not start');b.textContent='ANALYSIS RUNNING...';refreshStatus();}
 catch(e){b.disabled=false;b.textContent='START ANALYSIS ↗';document.getElementById('comparison').textContent=e.message;}
}
setInterval(refreshStatus,1000);refreshStatus();
</script>
</body>
</html>"""

pattern = r'PAGE\s*=\s*""".*?"""'
replacement = "PAGE = " + repr(html)
updated, count = re.subn(pattern, lambda _: replacement, source, count=1, flags=re.S)

if count != 1:
    raise SystemExit("Could not locate the existing PAGE HTML block. Dashboard was not changed.")

path.write_text(updated, encoding="utf-8")
print("Dashboard HTML replaced successfully.")
print("STRESSLAB marker:", "STRESSLAB" in updated)
print("UNDERSTAND marker:", "UNDERSTAND" in updated)
