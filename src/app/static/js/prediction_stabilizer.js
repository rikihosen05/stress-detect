(() => {
    const LABELS = ["No Stress", "Low Stress", "High Stress"];
    const history = [];
    const MAX_HISTORY = 7;
    const MIN_CONFIDENCE = 0.45;

    let lastRawLabel = null;
    let lastStableLabel = null;

    function stabilize() {
        const labelElement = document.getElementById("liveStressLabel");
        const confidenceElement = document.getElementById("liveStressConfidence");

        if (!labelElement || !confidenceElement) return;

        const rawLabel = labelElement.textContent.trim();
        const confidenceText = confidenceElement.textContent.trim();
        const confidence = parseFloat(confidenceText.replace("%", ""));

        if (!LABELS.includes(rawLabel)) return;
        if (!Number.isFinite(confidence)) return;

        // Avoid adding the same DOM update repeatedly.
        if (rawLabel === lastRawLabel) return;
        lastRawLabel = rawLabel;

        if (confidence < MIN_CONFIDENCE * 100) return;

        history.push(rawLabel);
        if (history.length > MAX_HISTORY) history.shift();

        const counts = {};
        LABELS.forEach(label => counts[label] = 0);
        history.forEach(label => counts[label]++);

        const winner = LABELS.reduce((a, b) =>
            counts[b] > counts[a] ? b : a
        );

        // Require a majority before changing the displayed result.
        const requiredVotes = Math.ceil(history.length * 0.6);

        if (counts[winner] >= requiredVotes) {
            lastStableLabel = winner;
            labelElement.dataset.stablePrediction = winner;
        } else if (lastStableLabel) {
            labelElement.dataset.stablePrediction = lastStableLabel;
        }
    }

    const observer = new MutationObserver(stabilize);

    function start() {
        const label = document.getElementById("liveStressLabel");
        const confidence = document.getElementById("liveStressConfidence");

        if (!label || !confidence) {
            setTimeout(start, 500);
            return;
        }

        observer.observe(label, {
            childList: true,
            characterData: true,
            subtree: true
        });

        observer.observe(confidence, {
            childList: true,
            characterData: true,
            subtree: true
        });

        console.log("Prediction stabilizer initialized.");
    }

    start();
})();
