from pathlib import Path

p = Path("src/app/three_model_dashboard.py")
s = p.read_text(encoding="utf-8")

start = s.index('PAGE = """')
end = s.index('\n\n\ndef read_output', start)

page = r'''PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>StressLab — Multimodal AI</title>

<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600;700;800&display=swap');

:root {
    --white: #ffffff;
    --black: #111111;
    --yellow: #f5ed35;
    --gray: #f0f0ed;
    --muted: #686868;
    --green: #b8f28b;
    --red: #ff8e83;
}

* { box-sizing: border-box; }

body {
    margin: 0;
    background: var(--white);
    color: var(--black);
    font-family: 'Space Grotesk', Arial, sans-serif;
}

.topbar {
    border-bottom: 3px solid var(--black);
    padding: 18px 5%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 15px;
}

.brand {
    font-size: 19px;
    font-weight: 800;
    letter-spacing: -1px;
}

.brand span {
    background: var(--yellow);
    padding: 3px 7px;
    border: 2px solid var(--black);
    margin-right: 7px;
}

.top-label {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1px;
}

main {
    max-width: 1180px;
    margin: auto;
    padding: 45px 5%;
}

.hero {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 20px;
    margin-bottom: 35px;
}

.eyebrow {
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

h1 {
    font-size: clamp(38px, 6vw, 68px);
    line-height: .98;
    letter-spacing: -4px;
    margin: 0;
    font-weight: 800;
}

.hero-highlight {
    background: var(--yellow);
    display: inline-block;
    padding: 0 9px 5px;
    border: 3px solid var(--black);
    transform: rotate(-1deg);
}

.hero-description {
    max-width: 300px;
    color: var(--muted);
    line-height: 1.6;
    font-size: 14px;
}

.panel {
    border: 3px solid var(--black);
    padding: 23px;
    margin-bottom: 25px;
    background: var(--white);
    box-shadow: 7px 7px 0 var(--black);
}

.panel-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}

h2 {
    margin: 0;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -.8px;
}

.tag {
    background: var(--yellow);
    border: 2px solid var(--black);
    padding: 5px 9px;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    font-weight: bold;
}

.controls {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}

button {
    border: 3px solid var(--black);
    padding: 14px 23px;
    background: var(--yellow);
    color: var(--black);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 14px;
    font-weight: 800;
    cursor: pointer;
    box-shadow: 4px 4px 0 var(--black);
    transition: .12s ease;
}

button:hover {
    transform: translate(2px, 2px);
    box-shadow: 2px 2px 0 var(--black);
}

button:active {
    transform: translate(4px, 4px);
    box-shadow: none;
}

button:disabled {
    opacity: .45;
    cursor: not-allowed;
    transform: none;
}

button.secondary {
    background: white;
}

.status-line {
    margin-top: 20px;
    padding: 12px;
    border: 2px solid var(--black);
    background: var(--gray);
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    font-weight: bold;
}

.status-dot {
    display: inline-block;
    width: 9px;
    height: 9px;
    background: #aaa;
    border: 1px solid var(--black);
    margin-right: 8px;
}

.cards {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
    margin: 28px 0;
}

.card {
    min-height: 175px;
    padding: 21px;
    border: 3px solid var(--black);
    box-shadow: 5px 5px 0 var(--black);
    background: white;
}

.card:nth-child(2) { background: #fff5f2; }
.card:nth-child(3) { background: #f4f1ff; }
.card:nth-child(4) { background: #eff8e9; }

.card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}

.card h3 {
    margin: 0;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 1px;
}

.card-number {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
}

.prediction {
    font-size: clamp(23px, 3vw, 32px);
    font-weight: 800;
    letter-spacing: -1.5px;
    margin: 27px 0 8px;
    overflow-wrap: anywhere;
}

.confidence {
    font-family: 'DM Mono', monospace;
    color: var(--muted);
    font-size: 11px;
}

.comparison-box {
    border: 3px solid var(--black);
    background: var(--yellow);
    padding: 22px;
    font-size: 20px;
    font-weight: 800;
    box-shadow: 5px 5px 0 var(--black);
}

pre {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: #f4f4f1;
    border: 2px solid var(--black);
    padding: 17px;
    min-height: 180px;
    max-height: 430px;
    overflow-y: auto;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    line-height: 1.8;
}

.note {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.7;
    margin-top: 28px;
    border-top: 2px solid var(--black);
    padding-top: 15px;
}

.footer {
    border-top: 3px solid var(--black);
    padding: 20px 5%;
    display: flex;
    justify-content: space-between;
    gap: 12px;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    font-weight: bold;
}

@media (max-width: 650px) {
    .hero { display: block; }
    .hero-description { margin-top: 22px; }
    .cards { grid-template-columns: 1fr; }
    h1 { letter-spacing: -2px; }
    .top-label { display: none; }
    main { padding-top: 30px; }
}
</style>
</head>

<body>

<header class="topbar">
    <div class="brand"><span>SL</span> STRESSLAB</div>
    <div class="top-label">MULTIMODAL AI / RESEARCH SYSTEM</div>
</header>

<main>

    <section class="hero">
        <div>
            <div class="eyebrow">01 / INTELLIGENT STRESS ANALYSIS</div>
            <h1>UNDERSTAND<br>YOUR <span class="hero-highlight">STATE.</span></h1>
        </div>
        <div class="hero-description">
            A three-model experimental system combining facial expression,
            vocal emotion and prerecorded EEG analysis.
        </div>
    </section>

    <section class="panel">
        <div class="panel-heading">
            <h2>Monitoring Control</h2>
            <span class="tag">SYSTEM CONTROL</span>
        </div>
        <p>Start a new inference session using your webcam and microphone.</p>
        <div class="controls">
            <button id="start" onclick="startMonitoring()">▶ START MONITORING</button>
            <button class="secondary" id="refresh" onclick="refreshStatus()">↻ REFRESH</button>
        </div>
        <div class="status-line">
            <span class="status-dot" id="statusDot"></span>
            <span id="status">SYSTEM READY — WAITING FOR INPUT</span>
        </div>
    </section>

    <div class="panel-heading">
        <h2>Model Predictions</h2>
        <span class="tag">02 / LIVE RESULTS</span>
    </div>

    <section class="cards">
        <div class="card">
            <div class="card-top">
                <h3>FACIAL CNN</h3>
                <span class="card-number">MODEL / 01</span>
            </div>
            <div class="prediction" id="facial">WAITING</div>
            <div class="confidence" id="facialConfidence">CONFIDENCE: --</div>
        </div>

        <div class="card">
            <div class="card-top">
                <h3>VOICE CNN</h3>
                <span class="card-number">MODEL / 02</span>
            </div>
            <div class="prediction" id="voice">WAITING</div>
            <div class="confidence" id="voiceConfidence">CONFIDENCE: --</div>
        </div>

        <div class="card">
            <div class="card-top">
                <h3>LIVE FUSION</h3>
                <span class="card-number">FACIAL + VOICE</span>
            </div>
            <div class="prediction" id="live">WAITING</div>
            <div class="confidence" id="liveConfidence">CONFIDENCE: --</div>
        </div>

        <div class="card">
            <div class="card-top">
                <h3>EEG CNN</h3>
                <span class="card-number">MODEL / 03</span>
            </div>
            <div class="prediction" id="eeg">WAITING</div>
            <div class="confidence" id="eegConfidence">CONFIDENCE: --</div>
        </div>
    </section>

    <section class="panel">
        <div class="panel-heading">
            <h2>Cross-Model Comparison</h2>
            <span class="tag">03 / AGREEMENT TEST</span>
        </div>
        <div class="comparison-box" id="comparison">
            WAITING FOR MODEL OUTPUT...
        </div>
    </section>

    <section class="panel">
        <div class="panel-heading">
            <h2>Inference Console</h2>
            <span class="tag">04 / SYSTEM LOGS</span>
        </div>
        <pre id="logs">System output will appear here after monitoring starts.</pre>
    </section>

    <p class="note">
        RESEARCH NOTE — EEG uses a prerecorded test-set sample and does not
        represent live brain activity. Emotion-derived labels are experimental
        proxy predictions, not clinical stress diagnoses. Model confidence
        should not be interpreted as prediction accuracy.
    </p>

</main>

<footer class="footer">
    <span>STRESSLAB / MULTIMODAL AI</span>
    <span>FACIAL · VOICE · EEG</span>
</footer>

<script>
let timer = null;

function extract(pattern, text) {
    const m = text.match(pattern);
    return m ? m[1].trim() : null;
}

function updateCards(text) {
    const facial = extract(/FACIAL CNN:\s*(.+)/, text);
    const voice = extract(/VOICE CNN:\s*(.+)/, text);
    const eeg = extract(/EEG CNN:\s*(.+)/, text);

    if (facial) document.getElementById("facial").textContent = facial.toUpperCase();
    if (voice) document.getElementById("voice").textContent = voice.toUpperCase();
    if (eeg) document.getElementById("eeg").textContent = eeg.toUpperCase();

    const liveSection = text.split("LIVE FACIAL + VOICE RESULT")[1] || "";
    const livePrediction = extract(/Prediction:\s*(.+)/, liveSection);
    if (livePrediction) document.getElementById("live").textContent = livePrediction.toUpperCase();

    const facialSection = text.split("FACIAL CNN:")[1] || "";
    const voiceSection = text.split("VOICE CNN:")[1] || "";
    const eegSection = text.split("EEG CNN:")[1] || "";

    const fc = extract(/Confidence:\s*([\d.]+%)/, facialSection);
    const vc = extract(/Confidence:\s*([\d.]+%)/, voiceSection);
    const ec = extract(/Confidence:\s*([\d.]+%)/, eegSection);
    const lc = extract(/Confidence:\s*([\d.]+%)/, liveSection);

    if (fc) document.getElementById("facialConfidence").textContent = "CONFIDENCE: " + fc;
    if (vc) document.getElementById("voiceConfidence").textContent = "CONFIDENCE: " + vc;
    if (ec) document.getElementById("eegConfidence").textContent = "CONFIDENCE: " + ec;
    if (lc) document.getElementById("liveConfidence").textContent = "CONFIDENCE: " + lc;

    const comparison = text.includes("DISAGREEMENT:")
        ? "DISAGREEMENT — LIVE AND EEG PREDICTIONS DIFFER."
        : text.includes("AGREEMENT:")
        ? "AGREEMENT — LIVE AND EEG PREDICTIONS MATCH."
        : null;

    if (comparison) document.getElementById("comparison").textContent = comparison;
}

async function startMonitoring() {
    const btn = document.getElementById("start");
    btn.disabled = true;
    document.getElementById("status").textContent = "STARTING MODEL INFERENCE...";
    document.getElementById("statusDot").style.background = "#f5ed35";
    document.getElementById("logs").textContent = "";

    try {
        const response = await fetch("/start", {method: "POST"});
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Could not start monitoring.");

        document.getElementById("status").textContent = data.message.toUpperCase();
        if (timer) clearInterval(timer);
        timer = setInterval(refreshStatus, 1000);
        refreshStatus();
    } catch (e) {
        document.getElementById("status").textContent = e.message.toUpperCase();
        document.getElementById("statusDot").style.background = "#ff8e83";
        btn.disabled = false;
    }
}

async function refreshStatus() {
    try {
        const response = await fetch("/status");
        const data = await response.json();
        document.getElementById("logs").textContent = data.output || "WAITING FOR OUTPUT...";
        updateCards(data.output || "");

        if (data.running) {
            document.getElementById("status").textContent = "INFERENCE RUNNING...";
            document.getElementById("statusDot").style.background = "#b8f28b";
        } else if (data.return_code !== null) {
            document.getElementById("status").textContent =
                data.return_code === 0 ? "INFERENCE COMPLETED." : "INFERENCE ERROR — CHECK CONSOLE.";
            document.getElementById("statusDot").style.background =
                data.return_code === 0 ? "#b8f28b" : "#ff8e83";
            document.getElementById("start").disabled = false;
            if (timer) clearInterval(timer);
        }
    } catch (e) {
        document.getElementById("status").textContent = "UNABLE TO REFRESH STATUS.";
    }
}
</script>

</body>
</html>
"""'''

p.write_text(s[:start] + page + s[end:], encoding="utf-8")
print("Light brutalist dashboard UI applied successfully.")
