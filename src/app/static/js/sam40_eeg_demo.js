(() => {
    const initEEGDemo = () => {
        if (document.getElementById("sam40-eeg-demo")) return;

        // Find the EEG Analysis page/section in the existing dashboard.
        let target = document.querySelector(
            '#eeg-analysis, #eegAnalysis, #eeg-analysis-section, [data-page="eeg-analysis"]'
        );

        if (!target) {
            const sections = [...document.querySelectorAll("section, main, .content-section, .page-section")];
            target = sections.find(el =>
                /EEG Analysis/i.test(el.querySelector("h1,h2,h3,.section-title")?.textContent || "")
            );
        }

        if (!target) {
            console.error("Could not locate the EEG Analysis dashboard section.");
            return;
        }

        const panel = document.createElement("div");
        panel.id = "sam40-eeg-demo";
        panel.style.cssText = `
            margin:24px 0;padding:24px;border:1px solid #334155;
            border-radius:16px;background:var(--card-bg,#111827);
            color:var(--text-color,#f8fafc);max-width:900px;
        `;

        panel.innerHTML = `
          <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:center">
            <div>
              <h2 style="margin:0 0 6px">SAM40 EEG CNN Demonstration</h2>
              <p style="margin:0;color:#94a3b8;font-size:13px">
                Offline prediction using a held-out EEG dataset sample
              </p>
            </div>
            <span style="font-size:12px;padding:6px 10px;border-radius:20px;background:#1e3a5f;color:#bfdbfe">
              OFFLINE DEMO
            </span>
          </div>
          <div style="margin-top:18px;display:flex;gap:12px;align-items:center;flex-wrap:wrap">
            <button id="sam40-eeg-run" type="button"
              style="border:0;border-radius:9px;padding:11px 18px;background:#2563eb;color:white;font-weight:600;cursor:pointer">
              Run EEG CNN Prediction
            </button>
            <span id="sam40-eeg-status" style="color:#94a3b8;font-size:13px">
              Ready to run
            </span>
          </div>
          <div id="sam40-eeg-result" style="display:none;margin-top:22px">
            <div style="padding:18px;border-radius:12px;background:#1e293b">
              <div style="font-size:12px;color:#94a3b8">PREDICTED CLASS</div>
              <div id="sam40-eeg-label" style="font-size:27px;font-weight:700;margin-top:5px">--</div>
              <div id="sam40-eeg-meta" style="font-size:12px;color:#94a3b8;margin-top:5px"></div>
            </div>
            <h3 style="margin:20px 0 12px;font-size:16px">Class probabilities</h3>
            <div id="sam40-eeg-bars"></div>
            <p style="font-size:12px;color:#fbbf24;margin:18px 0 0;line-height:1.5">
              Experimental result only. Labels are task-derived proxy labels, not a clinical diagnosis.
              Model confidence is not equivalent to real-world accuracy.
            </p>
          </div>
        `;

        target.appendChild(panel);

        const button = panel.querySelector("#sam40-eeg-run");
        const status = panel.querySelector("#sam40-eeg-status");

        button.addEventListener("click", async () => {
            button.disabled = true;
            button.style.opacity = ".6";
            status.textContent = "Loading EEG sample and running CNN...";

            try {
                const sampleResponse = await fetch("/api/eeg/sample");
                const sampleData = await sampleResponse.json();
                if (!sampleResponse.ok || !sampleData.success) {
                    throw new Error(sampleData.error || "Could not load EEG sample");
                }

                const predictionResponse = await fetch("/api/eeg/predict", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({eeg: sampleData.eeg})
                });

                const predictionData = await predictionResponse.json();
                if (!predictionResponse.ok || !predictionData.success) {
                    throw new Error(predictionData.error || "EEG prediction failed");
                }

                const result = predictionData.result;
                panel.querySelector("#sam40-eeg-result").style.display = "block";
                panel.querySelector("#sam40-eeg-label").textContent = result.prediction;
                panel.querySelector("#sam40-eeg-meta").textContent =
                    `${result.model} · Checkpoint epoch ${result.model_epoch} · Input ${sampleData.shape.join(" × ")}`;

                const bars = panel.querySelector("#sam40-eeg-bars");
                bars.innerHTML = "";

                ["No Stress", "Low Stress", "High Stress"].forEach(label => {
                    const probability = Number(result.probabilities[label] || 0);
                    const row = document.createElement("div");
                    row.style.cssText = "margin:12px 0";
                    const heading = document.createElement("div");
                    heading.style.cssText = "display:flex;justify-content:space-between;font-size:13px;margin-bottom:6px";
                    const name = document.createElement("span");
                    name.textContent = label;
                    const value = document.createElement("strong");
                    value.textContent = `${(probability * 100).toFixed(2)}%`;
                    heading.append(name, value);

                    const track = document.createElement("div");
                    track.style.cssText = "height:9px;border-radius:10px;background:#334155;overflow:hidden";
                    const fill = document.createElement("div");
                    fill.style.cssText = `height:100%;width:${Math.max(0, Math.min(100, probability * 100))}%;background:#3b82f6;border-radius:10px`;
                    track.appendChild(fill);
                    row.append(heading, track);
                    bars.appendChild(row);
                });

                status.textContent = "Prediction completed successfully";
            } catch (error) {
                status.textContent = `Error: ${error.message}`;
            } finally {
                button.disabled = false;
                button.style.opacity = "1";
            }
        });
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", initEEGDemo);
    } else {
        initEEGDemo();
    }
})();
