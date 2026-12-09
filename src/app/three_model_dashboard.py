from flask import Flask, jsonify, render_template_string
from pathlib import Path
import subprocess
import threading
import sys
import time
import os

ROOT = Path(__file__).resolve().parents[2]
INFERENCE = ROOT / "src" / "realtime" / "three_model_inference.py"
EEG_SAMPLE = ROOT / "data" / "processed" / "sam40_demo_eeg_window.npy"

app = Flask(__name__)

process = None
output_lines = []
running = False
lock = threading.Lock()
return_code = None

PAGE = '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="UTF-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>STRESSLAB | Multimodal Stress Detection</title>\n<style>\n*{box-sizing:border-box}\nbody{margin:0;background:#0b0b0b;color:#eee;font-family:\'Space Grotesk\',Arial,sans-serif}\nheader{background:#111;color:#fff;border-bottom:1px solid #303030;padding:14px 4%;display:flex;align-items:center;justify-content:space-between}\n.brand{font-size:18px;font-weight:700}\n.brand span{display:none}\nmain{max-width:1100px;margin:auto;padding:24px 4%}\nh1{font-size:25px;letter-spacing:0;margin:0 0 12px}\nh1 span{color:#b9e875}\nh2,h3{color:#f5f5f5}\np{color:#aaa;line-height:1.5}\n.hero{margin:0 0 20px;display:block}\n.hero h1{font-size:25px;letter-spacing:0}\n.hero p{display:none}\n.note{display:none}\n.section{margin:25px 0 12px;padding-bottom:10px;border-bottom:1px solid #303030;display:flex;justify-content:space-between}\n.section h2{font-size:15px;margin:0}\n.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}\n.card,.comparison,.control{background:#171717;color:#eee;border:1px solid #303030;border-radius:8px;padding:18px;box-shadow:none}\n.card{min-height:140px}\n.card h3{font-size:17px}\n.tag{display:inline-block;background:#252d1b;color:#b9e875;border-radius:4px;padding:5px 8px;font-size:10px}\n.prediction{font-size:22px;font-weight:700;color:#fff}\n.confidence,.mono,.eyebrow{color:#999;font-family:\'DM Mono\',monospace;font-size:11px;letter-spacing:1px}\n.comparison{background:#191919}\n.comparison h2{font-size:20px}\n.control{display:flex;justify-content:space-between;align-items:center;gap:18px}\nbutton{background:#b9e875;color:#111;border:0;border-radius:6px;padding:12px 18px;font-weight:bold;cursor:pointer}\nbutton:disabled{opacity:.5}\n.console{font-family:\'DM Mono\',monospace;background:#050505;color:#ccc;border:1px solid #303030;border-radius:8px;padding:16px;white-space:pre-wrap;max-height:260px;overflow:auto}\nfooter{margin-top:30px;border-top:1px solid #303030;padding-top:14px;color:#888}\n@media(max-width:720px){.cards{grid-template-columns:1fr}.control{align-items:flex-start;flex-direction:column}}\n</style>\n</head>\n<body>\n<header><div class="brand">Stress Detection</div><div class="mono" id="serverStatus">SYSTEM READY</div></header>\n<main>\n\n\n<div class="section"><h2>Model Outputs</h2></div>\n<section class="cards">\n<div class="card"><span class="tag">LIVE INPUT / 01</span><h3>Facial CNN</h3><div class="prediction" id="facial">Waiting...</div><div class="confidence" id="facialConf">Confidence: --</div></div>\n<div class="card"><span class="tag">LIVE INPUT / 02</span><h3>Voice CNN</h3><div class="prediction" id="voice">Waiting...</div><div class="confidence" id="voiceConf">Confidence: --</div></div>\n<div class="card"><span class="tag">OFFLINE / 03</span><h3>EEG CNN</h3><div class="prediction" id="eeg">Waiting...</div><div class="confidence" id="eegConf">Confidence: --</div></div>\n</section>\n<div class="section"><h2>Multimodal Comparison</h2></div>\n<section class="comparison"><div class="mono">COMPARISON RESULT</div><h2 id="comparison">Awaiting analysis...</h2><p id="comparisonDetail">Start monitoring to compare live facial and voice predictions with the prerecorded EEG prediction.</p></section>\n<div class="section"><h2>Monitoring</h2></div>\n<section class="control"><div><h2>Live Monitoring</h2><p>Webcam and microphone input</p></div><button id="startButton" onclick="startMonitoring()">START ANALYSIS ↗</button></section>\n<div class="section"><h2>Inference Console</h2></div>\n<div class="console" id="console">STRESSLAB INITIALIZED. Waiting for monitoring session...</div>\n\n</main>\n<script>\nasync function refreshStatus(){\n try{\n  const r=await fetch(\'/status\',{cache:\'no-store\'}),d=await r.json(),log=d.logs||\'\';\n  document.getElementById(\'console\').textContent=log||\'Waiting for inference output...\';\n  document.getElementById(\'console\').scrollTop=999999;\n  document.getElementById(\'serverStatus\').textContent=d.running?\'ANALYSIS RUNNING\':\'SYSTEM READY\';\n  for(const [label,id,cid] of [[\'FACIAL CNN:\',\'facial\',\'facialConf\'],[\'VOICE CNN:\',\'voice\',\'voiceConf\'],[\'EEG CNN:\',\'eeg\',\'eegConf\']]){\n   const i=log.indexOf(label);\n   if(i>=0){const part=log.slice(i+label.length).trimStart(),pred=part.split(/\\r?\\n/)[0];document.getElementById(id).textContent=pred;const m=part.match(/Confidence:\\s*([\\d.]+%)/);if(m)document.getElementById(cid).textContent=\'Confidence: \'+m[1];}\n  }\n  if(log.includes(\'AGREEMENT:\'))document.getElementById(\'comparison\').textContent=\'MODEL AGREEMENT\';\n  if(log.includes(\'DISAGREEMENT:\'))document.getElementById(\'comparison\').textContent=\'MODEL DISAGREEMENT\';\n  const live=log.match(/Live facial\\+voice:\\s*([^\\r\\n]+)/i),eeg=log.match(/EEG:\\s*([^\\r\\n]+)/i);\n  if(live&&eeg)document.getElementById(\'comparisonDetail\').textContent=\'Live facial + voice: \'+live[1]+\' | EEG: \'+eeg[1];\n  if(!d.running){const b=document.getElementById(\'startButton\');b.disabled=false;b.textContent=\'START ANALYSIS ↗\';}\n }catch(e){document.getElementById(\'serverStatus\').textContent=\'SERVER ERROR\';}\n}\nasync function startMonitoring(){\n const b=document.getElementById(\'startButton\');b.disabled=true;b.textContent=\'STARTING...\';\n document.getElementById(\'comparison\').textContent=\'Analysis in progress...\';\n try{const r=await fetch(\'/start\',{method:\'POST\'}),d=await r.json();if(!r.ok)throw Error(d.error||\'Could not start\');b.textContent=\'ANALYSIS RUNNING...\';refreshStatus();}\n catch(e){b.disabled=false;b.textContent=\'START ANALYSIS ↗\';document.getElementById(\'comparison\').textContent=e.message;}\n}\nsetInterval(refreshStatus,1000);refreshStatus();\n</script>\n</body>\n</html>'

def read_output(proc):
    global running, return_code
    try:
        for line in iter(proc.stdout.readline, ""):
            with lock:
                output_lines.append(line.rstrip())
                if len(output_lines) > 1500:
                    del output_lines[:300]
        proc.wait()
    finally:
        with lock:
            return_code = proc.returncode
            running = False

@app.route("/")
def home():
    return render_template_string(PAGE)

@app.route("/start", methods=["POST"])
def start():
    global process, running, return_code

    with lock:
        if running:
            return jsonify({"error": "Monitoring is already running."}), 409

        if not INFERENCE.exists():
            return jsonify({"error": f"Inference script not found: {INFERENCE}"}), 500

        if not EEG_SAMPLE.exists():
            return jsonify({
                "error": "EEG sample not found. Run extract_eeg_demo.py first."
            }), 400

        output_lines.clear()
        return_code = None

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        try:
            process = subprocess.Popen(
                [
                    sys.executable, "-u", str(INFERENCE),
                    "--eeg", str(EEG_SAMPLE)
                ],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env
            )
            running = True
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    threading.Thread(target=read_output, args=(process,), daemon=True).start()
    return jsonify({"message": "Inference started. Webcam and microphone will activate."})

@app.route("/status")
def status():
    with lock:
        return jsonify({
            "running": running,
            "return_code": return_code,
            "output": "\n".join(output_lines)
        })

if __name__ == "__main__":
    print("Dashboard: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
