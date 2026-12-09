(() => {
    const VALID = ["No Stress", "Low Stress", "High Stress"];
    let lastPrediction = "";
    let running = false;

    async function compareLivePrediction(liveLabel) {
        if (running || !VALID.includes(liveLabel) || liveLabel === lastPrediction) return;

        running = true;
        lastPrediction = liveLabel;

        try {
            const sampleResponse = await fetch("/api/eeg/sample");
            const sample = await sampleResponse.json();

            if (!sample.success) throw new Error(sample.error || "EEG sample unavailable");

            const predictionResponse = await fetch("/api/eeg/predict", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({eeg: sample.eeg})
            });

            const predictionData = await predictionResponse.json();
            if (!predictionData.success) {
                throw new Error(predictionData.error || "EEG prediction failed");
            }

            const eegLabel = predictionData.result.prediction;

            const comparisonResponse = await fetch("/api/eeg/compare", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({
                    live_prediction: liveLabel,
                    eeg_prediction: eegLabel
                })
            });

            const comparison = await comparisonResponse.json();
            if (!comparison.success) {
                throw new Error(comparison.error || "Comparison failed");
            }

            renderComparison(comparison, predictionData.result);
        } catch (error) {
            showError(error.message);
        } finally {
            running = false;
        }
    }

    function getPanel() {
        let panel = document.getElementById("live-eeg-comparison");

        if (!panel) {
            panel = document.createElement("div");
            panel.id = "live-eeg-comparison";
            panel.style.cssText = `
                margin:20px 0;padding:22px;border-radius:15px;
                border:1px solid #475569;background:#111827;
                color:#f8fafc;max-width:850px;
            `;

            panel.innerHTML = `
                <h3 style="margin:0 0 8px">Live Multimodal + EEG Comparison</h3>
                <p style="font-size:12px;color:#94a3b8;margin:0 0 18px">
                    Live facial + voice prediction compared with the offline SAM40 EEG CNN
                </p>
                <div id="live-eeg-content">Waiting for live monitoring prediction...</div>
            `;

            const existing = document.getElementById("sam40-eeg-demo");
            if (existing) {
                existing.appendChild(panel);
            } else {
                const liveLabel = document.getElementById("liveStressLabel");
                const parent = liveLabel?.closest("section, .card, .dashboard-card") || liveLabel?.parentElement;
                if (parent) parent.appendChild(panel);
                else document.body.appendChild(panel);
            }
        }

        return panel;
    }

    function renderComparison(data, eegResult) {
        const panel = getPanel();
        const content = panel.querySelector("#live-eeg-content");

        const statusColor = data.agreement ? "#22c55e" : "#f59e0b";
        const statusText = data.agreement ? "AGREE" : "DIFFER";

        content.innerHTML = `
            <div style="padding:15px;border-radius:12px;background:#1e293b;margin-bottom:15px">
                <div style="font-size:12px;color:#94a3b8">COMPARISON RESULT</div>
                <div style="font-size:27px;font-weight:800;color:${statusColor};margin-top:5px">
                    ${statusText}
                </div>
                <div style="font-size:13px;color:#cbd5e1;margin-top:6px">
                    ${data.message}
                </div>
            </div>
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px">
                <div style="padding:16px;background:#1e293b;border-radius:10px">
                    <div style="font-size:12px;color:#94a3b8">LIVE FACIAL + VOICE</div>
                    <div style="font-size:20px;font-weight:700;margin-top:8px">
                        ${data.live_prediction}
                    </div>
                </div>
                <div style="padding:16px;background:#1e293b;border-radius:10px">
                    <div style="font-size:12px;color:#94a3b8">OFFLINE EEG CNN</div>
                    <div style="font-size:20px;font-weight:700;margin-top:8px">
                        ${data.eeg_prediction}
                    </div>
                </div>
            </div>
            <div style="margin-top:14px;font-size:12px;color:#94a3b8">
                EEG model: ${eegResult.model} · Epoch ${eegResult.model_epoch}
                · Validation macro-F1: ${Number(eegResult.validation_macro_f1).toFixed(3)}
            </div>
            <p style="font-size:12px;color:#fbbf24;line-height:1.5;margin-top:14px">
                EEG uses a held-out offline dataset sample, not live EEG acquisition.
                Its labels are task-derived proxies, not clinically validated diagnoses.
            </p>
        `;
    }

    function showError(message) {
        const panel = getPanel();
        panel.querySelector("#live-eeg-content").textContent = "Comparison error: " + message;
    }

    function start() {
        const label = document.getElementById("liveStressLabel");

        if (!label) {
            console.warn("Live stress label element not found.");
            return;
        }

        const observer = new MutationObserver(() => {
            const value = label.textContent.trim();
            if (VALID.includes(value)) compareLivePrediction(value);
        });

        observer.observe(label, {
            childList: true,
            characterData: true,
            subtree: true
        });

        const initial = label.textContent.trim();
        if (VALID.includes(initial)) compareLivePrediction(initial);

        console.log("Live EEG comparison integration initialized.");
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start);
    } else {
        start();
    }
})();
