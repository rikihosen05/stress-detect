
document.addEventListener("DOMContentLoaded", () => {

    // ----------------------------------
    // PAGE NAVIGATION
    // ----------------------------------

    const navItems = document.querySelectorAll(".nav-item");

    const views = {
        overview: document.getElementById("overviewView"),
        live: document.getElementById("liveView"),
        facial: document.getElementById("facialView"),
        voice: document.getElementById("voiceView"),
        eeg: document.getElementById("eegView"),
        history: document.getElementById("historyView"),
        reports: document.getElementById("reportsView"),
        mas: document.getElementById("masView")
    };


    async function updateLiveStressStatus() {
        const page = document.getElementById("liveView");
        if (!page || page.classList.contains("hidden")) return;

        const setText = (id, value) => {
            const element = document.getElementById(id);
            if (element) element.textContent = value;
        };

        try {
            const [stressResponse, facialResponse, voiceResponse] = await Promise.all([
                fetch("/api/stress/live"),
                fetch("/api/facial/status"),
                fetch("/api/voice/status")
            ]);

            if (!stressResponse.ok) {
                throw new Error("Live stress endpoint HTTP " + stressResponse.status);
            }

            const data = await stressResponse.json();
            const facial = facialResponse.ok ? await facialResponse.json() : {};
            const voice = voiceResponse.ok ? await voiceResponse.json() : {};

            const prediction = data.latest_prediction || {};
            const probabilities = prediction.probabilities || {};

            const percent = value =>
                value !== undefined && value !== null && Number.isFinite(Number(value))
                    ? (Number(value) * 100).toFixed(1) + "%"
                    : "--";

            setText("liveModelStatus",
                data.prediction_ready ? "PREDICTION READY" : "WAITING FOR INPUT");

            setText("liveStressLabel", prediction.label || "--");
            setText("liveStressConfidence", percent(prediction.confidence));
            setText("livePredictionCount", data.predictions_count ?? 0);

            setText("liveNoStress", percent(probabilities["No Stress"]));
            setText("liveLowStress", percent(probabilities["Low Stress"]));
            setText("liveHighStress", percent(probabilities["High Stress"]));

            setText("liveFacialStatus",
                "Facial input: " + (facial.running ? "Running" : "Stopped"));

            setText("liveVoiceStatus",
                "Voice input: " + (voice.running ? "Running" : "Stopped"));

            setText("liveInputStatus",
                facial.running && voice.running ? "INPUTS ACTIVE" : "INPUTS INCOMPLETE");

            setText("liveSyncStatus",
                data.prediction_ready
                    ? "Synchronization: Prediction received"
                    : "Synchronization: Waiting for synchronized inputs");

            let message = data.last_error
                ? "Model error: " + data.last_error
                : data.prediction_ready
                    ? "Latest synchronized multimodal prediction received."
                    : "Waiting for a complete 10-second facial and voice window.";

            if (!facial.running) message += " Camera is stopped.";

            setText("liveAnalysisMessage", message);

        } catch (error) {
            console.error("Live stress status error:", error);
            setText("liveModelStatus", "CONNECTION ERROR");
            setText("liveAnalysisMessage", error.message);
        }
    }
    function showView(viewName) {

        Object.values(views).forEach(view => {
            if (view) view.classList.add("hidden");
        });

        if (views[viewName]) {
            views[viewName].classList.remove("hidden");
        }

        navItems.forEach(item => {
            item.classList.toggle(
                "active",
                item.dataset.view === viewName
            );
        });

                if (viewName === "live") updateLiveStressStatus();

        if (viewName === "facial") {
            updateFacialStatus();
        }

        if (viewName === "history") {
            loadHistory();
        }
        if (viewName === "reports") {
            loadReportSessionData();
            loadReportEegData();
        }
    }

    navItems.forEach(item => {
        item.addEventListener("click", event => {
            event.preventDefault();
            showView(item.dataset.view);
        });
    });


    // ----------------------------------
    // BACKEND CONNECTION
    // ----------------------------------

    fetch("/api/health")
        .then(response => {
            if (!response.ok) {
                throw new Error("Backend unavailable");
            }
            return response.json();
        })
        .then(data => {
            console.log("Backend status:", data);
        })
        .catch(error => {
            console.error("Backend connection error:", error);
        });


    // ----------------------------------
    // FACIAL DASHBOARD ELEMENTS
    // ----------------------------------

    const startFacialBtn =
        document.getElementById("startFacialBtn");

    const stopFacialBtn =
        document.getElementById("stopFacialBtn");

    const facialVideo =
        document.getElementById("facialVideo");

    const cameraPlaceholder =
        document.getElementById("cameraPlaceholder");

    const facialStatus =
        document.getElementById("facialStatus");

    const faceStatus =
        document.getElementById("faceStatus");

    const facialAnalysisMessage =
        document.getElementById("facialAnalysisMessage");


    // ----------------------------------
    // UPDATE FEATURE MEASUREMENTS
    // ----------------------------------

    function updateFeature(id, value) {

        const element = document.getElementById(id);

        if (!element) return;

        element.textContent =
            typeof value === "number"
                ? value.toFixed(4)
                : "--";
    }


    function updateFacialFeatures(features) {

        if (!features) return;

        updateFeature("meanEar", features.mean_ear);

        updateFeature(
            "mouthRatio",
            features.mouth_aspect_ratio
        );

        updateFeature(
            "headMovement",
            features.head_movement
        );

        updateFeature(
            "symmetryError",
            features.facial_symmetry_error
        );

        updateFeature(
            "leftBrow",
            features.left_brow_eye_distance
        );

        updateFeature(
            "rightBrow",
            features.right_brow_eye_distance
        );
    }


    // ----------------------------------
    // CAMERA STATUS
    // ----------------------------------

    async function updateFacialStatus() {

        try {

            const response = await fetch(
                "/api/facial/status"
            );

            if (!response.ok) {
                throw new Error("Unable to retrieve facial status");
            }

            const data = await response.json();

            if (data.error) {
                facialStatus.textContent = "CAMERA ERROR";
                faceStatus.textContent = data.error;
                facialAnalysisMessage.textContent = data.error;
                return;
            }

            if (data.running) {

                facialStatus.textContent = "MONITORING";

                stopFacialBtn.disabled = false;
                startFacialBtn.disabled = true;

                cameraPlaceholder.style.display = "none";

                faceStatus.textContent =
                    data.face_detected
                        ? "FACE DETECTED"
                        : "NO FACE DETECTED";

                facialAnalysisMessage.textContent =
                    data.face_detected
                        ? "Facial landmarks detected. Feature extraction is running."
                        : "Camera active. Waiting for a face.";

                updateFacialFeatures(data.features);

            } else {

                facialStatus.textContent = "CAMERA STOPPED";
                faceStatus.textContent = "NO FACE DETECTED";

                startFacialBtn.disabled = false;
                stopFacialBtn.disabled = true;

                cameraPlaceholder.style.display = "flex";

                facialAnalysisMessage.textContent =
                    "Camera is stopped. Start monitoring to collect new measurements.";
            }

        } catch (error) {

            console.error("Facial status error:", error);

            facialStatus.textContent = "CONNECTION ERROR";
            facialAnalysisMessage.textContent =
                "Could not connect to the facial monitoring service.";
        }
    }


    // ----------------------------------
    // START FACIAL MONITORING
    // ----------------------------------

    if (startFacialBtn) {

        startFacialBtn.addEventListener("click", async () => {

            startFacialBtn.disabled = true;

            facialStatus.textContent = "STARTING";
            facialAnalysisMessage.textContent =
                "Requesting webcam access...";

            try {

                const response = await fetch(
                    "/api/facial/start",
                    { method: "POST" }
                );

                if (!response.ok) {
                    throw new Error("Could not start camera");
                }

                const data = await response.json();

                console.log("Facial monitoring:", data);

                cameraPlaceholder.style.display = "none";

                facialVideo.src =
                    "/api/facial/video?t=" + Date.now();

                await updateFacialStatus();

            } catch (error) {

                console.error(error);

                facialStatus.textContent = "START FAILED";

                facialAnalysisMessage.textContent =
                    "Unable to start webcam. Check camera permissions.";

                startFacialBtn.disabled = false;
            }
        });
    }


    // ----------------------------------
    // STOP FACIAL MONITORING
    // ----------------------------------

    if (stopFacialBtn) {

        stopFacialBtn.addEventListener("click", async () => {

            stopFacialBtn.disabled = true;

            try {

                const response = await fetch(
                    "/api/facial/stop",
                    { method: "POST" }
                );

                if (!response.ok) {
                    throw new Error("Could not stop camera");
                }

                const data = await response.json();

                console.log("Facial monitoring:", data);

                facialVideo.removeAttribute("src");

                await updateFacialStatus();

            } catch (error) {

                console.error(error);

                facialAnalysisMessage.textContent =
                    "Unable to stop webcam. Please try again.";

                stopFacialBtn.disabled = false;
            }
        });
    }


    // ----------------------------------
    // PERIODIC FEATURE UPDATES
    // ----------------------------------

    setInterval(() => {

        if (
            views.facial &&
            !views.facial.classList.contains("hidden")
        ) {
            updateFacialStatus();
        }

    }, 750);


    // ----------------------------------
    // MAIN DASHBOARD MONITORING BUTTON
    // ----------------------------------

    const startButton = document.getElementById("startButton");

if (startButton) {
    startButton.addEventListener("click", async () => {
        showView("live");

        startButton.disabled = true;
        startButton.textContent = "Starting Monitoring...";

        const results = await Promise.allSettled([
            fetch("/api/facial/start", { method: "POST" }),
            fetch("/api/voice/start", { method: "POST" })
        ]);

        // SAM40_EEG_START_MONITORING_INTEGRATION
        // Run prerecorded EEG CNN inference separately.
        runMonitoringEEG();


        const names = ["Camera", "Microphone"];

        results.forEach((result, index) => {
            if (
                result.status === "rejected" ||
                !result.value.ok
            ) {
                console.error(
                    names[index] + " start failed:",
                    result.status === "rejected"
                        ? result.reason
                        : result.value.status
                );
            }
        });
        const facialStarted = results[0].status === "fulfilled" &&
                      results[0].value.ok;

if (facialStarted) {
    const overlay = document.getElementById("monitorCameraOverlay");
const video = document.getElementById("monitorCameraVideo");

if (overlay && video) {
    overlay.style.display = "block";
    video.src = "/api/facial/video?t=" + Date.now();
}
    const facialVideo = document.getElementById("facialVideo");
    const cameraPlaceholder = document.getElementById("cameraPlaceholder");

    if (facialVideo) {
    facialVideo.style.setProperty("display", "block", "important");
    facialVideo.style.width = "100%";
    facialVideo.style.height = "auto";
    facialVideo.style.minHeight = "320px";
    facialVideo.style.objectFit = "contain";
    facialVideo.src = "/api/facial/video?t=" + Date.now();

    facialVideo.onerror = () => {
        console.error("Camera video stream failed to display.");
    };
}

    if (cameraPlaceholder) {
        cameraPlaceholder.style.display = "none";
    }
}
        await updateLiveStressStatus();

        startButton.disabled = false;
        startButton.textContent = "Start Monitoring";
    });
}
// ----------------------------------
// STOP ALL LIVE MONITORING
// ----------------------------------

const stopMonitoringBtn =
    document.getElementById("stopMonitoringBtn");

if (stopMonitoringBtn) {
    stopMonitoringBtn.addEventListener("click", async () => {

        stopMonitoringBtn.disabled = true;
        stopMonitoringBtn.textContent = "STOPPING...";

        try {
            const results = await Promise.allSettled([
                fetch("/api/facial/stop", { method: "POST" }),
                fetch("/api/voice/stop", { method: "POST" })
            ]);

            results.forEach((result, index) => {
                if (
                    result.status === "rejected" ||
                    !result.value.ok
                ) {
                    console.error(
                        index === 0 ? "Camera stop failed" : "Voice stop failed",
                        result
                    );
                }
            });

            const overlay =
                document.getElementById("monitorCameraOverlay");

            const video =
                document.getElementById("monitorCameraVideo");

            if (video) {
                video.removeAttribute("src");
            }

            if (overlay) {
                overlay.style.display = "none";
            }

            await updateLiveStressStatus();

        } finally {
            stopMonitoringBtn.disabled = false;
            stopMonitoringBtn.textContent = "■ STOP MONITORING";
        }
    });
}
    // ----------------------------------
    // Live Stress page refresh
    setInterval(() => {
        const page = document.getElementById("liveView");
        if (page && !page.classList.contains("hidden")) {
            updateLiveStressStatus();
        }
    }, 1000);
    // INITIALIZE
    // ----------------------------------

    showView("overview");

// =========================================
// VOICE ANALYSIS DASHBOARD
// =========================================

const voiceView = document.getElementById("voiceView");

const startVoiceBtn = document.getElementById("startVoiceBtn");
const stopVoiceBtn = document.getElementById("stopVoiceBtn");

const voiceStatus = document.getElementById("voiceStatus");
const voiceInputStatus = document.getElementById("voiceInputStatus");

function setVoiceText(id, value) {
    const element = document.getElementById(id);

    if (element) {
        element.textContent = value;
    }
}

function formatVoiceValue(value, decimals = 3) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) {
        return "--";
    }

    return Number(value).toFixed(decimals);
}

function getTemporalValue(data, possibleKeys) {
    for (const key of possibleKeys) {
        if (data && data[key] !== undefined && data[key] !== null) {
            return data[key];
        }
    }

    return null;
}

async function updateVoiceStatus() {
    if (!voiceView || voiceView.classList.contains("hidden")) {
        return;
    }

    try {
        const response = await fetch("/api/voice/status");

        if (!response.ok) {
            throw new Error("Unable to retrieve voice status.");
        }

        const data = await response.json();

        const running = data.running === true;
        const features = data.features || {};
        const temporal = data.temporal_features || {};

        // Monitoring status
        setVoiceText(
            "voiceStatus",
            running ? "MICROPHONE ACTIVE" : "MICROPHONE STOPPED"
        );

        setVoiceText(
            "voiceInputStatus",
            running ? "RECORDING" : "INACTIVE"
        );

        setVoiceText(
            "processedSegments",
            data.processed_segments ?? 0
        );

        if (startVoiceBtn) {
            startVoiceBtn.disabled = running;
        }

        if (stopVoiceBtn) {
            stopVoiceBtn.disabled = !running;
        }

        // Latest acoustic features
        setVoiceText("voicePitch", formatVoiceValue(features.pitch_mean, 2));
        setVoiceText("voicePitchStd", formatVoiceValue(features.pitch_std, 2));

        setVoiceText("voiceRms", formatVoiceValue(features.rms_mean, 5));
        setVoiceText("voiceRmsStd", formatVoiceValue(features.rms_std, 5));

        setVoiceText("voiceZcr", formatVoiceValue(features.zcr_mean, 4));

        const voicedRatio = features.voiced_ratio;

        setVoiceText(
            "voiceRatio",
            voicedRatio !== undefined && voicedRatio !== null
                ? (Number(voicedRatio) * 100).toFixed(1) + "%"
                : "--"
        );

        // Temporal analysis
        const temporalPitch = temporal.pitch_mean_average;

const temporalPitchStd = temporal.pitch_mean_variation;

const temporalRms = temporal.rms_mean_average;

const temporalZcr = temporal.zcr_mean_average;

        setVoiceText("temporalPitch", formatVoiceValue(temporalPitch, 2));

        setVoiceText(
            "temporalPitchVariation",
            formatVoiceValue(temporalPitchStd, 2)
        );

        setVoiceText("temporalRms", formatVoiceValue(temporalRms, 5));
        setVoiceText("temporalZcr", formatVoiceValue(temporalZcr, 4));

        // MFCC coefficients
        const mfccGrid = document.getElementById("mfccGrid");
        const mfccValues = features.mfcc_mean;

        if (mfccGrid && Array.isArray(mfccValues)) {
            mfccGrid.innerHTML = "";

            mfccValues.forEach((value, index) => {
                const item = document.createElement("div");

                item.className = "mfcc-value";
                item.textContent =
                    `C${index + 1}: ${formatVoiceValue(value, 2)}`;

                mfccGrid.appendChild(item);
            });
        }

        // Analysis message
        if (data.error) {
            setVoiceText("voiceAnalysisMessage", "Microphone error: " + data.error);
        } else if (!running) {
            setVoiceText(
                "voiceAnalysisMessage",
                "Microphone monitoring is stopped. Start monitoring to collect new audio features."
            );
        } else if (Number(voicedRatio || 0) > 0) {
            setVoiceText(
                "voiceAnalysisMessage",
                "Microphone active. Voice activity detected in the latest audio segment. Acoustic features are being updated."
            );
        } else {
            setVoiceText(
                "voiceAnalysisMessage",
                "Microphone active. No voiced speech detected in the latest audio segment. Try speaking clearly near the microphone."
            );
        }

    } catch (error) {
        console.error("Voice status error:", error);

        setVoiceText(
            "voiceAnalysisMessage",
            "Unable to connect to the voice monitoring service."
        );
    }
}


// Start microphone monitoring
if (startVoiceBtn) {
    startVoiceBtn.addEventListener("click", async () => {
        startVoiceBtn.disabled = true;

        try {
            const response = await fetch("/api/voice/start", {
                method: "POST"
            });

            if (!response.ok) {
                throw new Error("Could not start microphone monitoring.");
            }

            await updateVoiceStatus();

        } catch (error) {
            console.error(error);

            setVoiceText(
                "voiceAnalysisMessage",
                "Could not start microphone monitoring. Check the Flask terminal."
            );

            startVoiceBtn.disabled = false;
        }
    });
}


// Stop microphone monitoring
if (stopVoiceBtn) {
    stopVoiceBtn.addEventListener("click", async () => {
        stopVoiceBtn.disabled = true;

        try {
            const response = await fetch("/api/voice/stop", {
                method: "POST"
            });

            if (!response.ok) {
                throw new Error("Could not stop microphone monitoring.");
            }

            await updateVoiceStatus();

        } catch (error) {
            console.error(error);

            setVoiceText(
                "voiceAnalysisMessage",
                "Could not stop microphone monitoring."
            );

            stopVoiceBtn.disabled = false;
        }
    });
}


// Refresh voice measurements every 750 milliseconds
setInterval(() => {
    if (voiceView && !voiceView.classList.contains("hidden")) {
        updateVoiceStatus();
    }
}, 750);
// ==========================================
// MONITORING HISTORY - API INTEGRATION
// ==========================================

const refreshHistoryBtn =
    document.getElementById("refreshHistoryBtn");

async function loadHistory() {

    const tableBody =
        document.getElementById("historyTableBody");

    const message =
        document.getElementById("historyMessage");

    if (!tableBody || !message) return;

    message.textContent = "Loading monitoring history...";

    try {

        const response = await fetch("/api/sessions/history");

        if (!response.ok) {
            throw new Error("Unable to load session history.");
        }

        const data = await response.json();
        const sessions = data.sessions || [];

        // Update summary statistics

        const total = sessions.length;

        const completed = sessions.filter(
            session => session.status === "completed"
        ).length;

        const active = sessions.filter(
            session => session.status === "active"
        ).length;

        document.getElementById("historyTotal").textContent = total;
        document.getElementById("historyCompleted").textContent = completed;
        document.getElementById("historyActive").textContent = active;

        document.getElementById("historyRecordCount").textContent =
            `${total} RECORDS`;

        // Clear existing table rows

        tableBody.replaceChildren();

        if (sessions.length === 0) {

            const row = document.createElement("tr");
            const cell = document.createElement("td");

            cell.colSpan = 6;
            cell.textContent = "No monitoring sessions recorded yet.";

            row.appendChild(cell);
            tableBody.appendChild(row);

            message.textContent =
                "No monitoring history is available.";

            return;
        }

        // Format duration

        function formatDuration(seconds) {

            if (seconds === null || seconds === undefined) {
                return "In progress";
            }

            const totalSeconds = Math.max(0, Math.floor(seconds));

            const minutes = Math.floor(totalSeconds / 60);
            const remainingSeconds = totalSeconds % 60;

            if (minutes >= 60) {

                const hours = Math.floor(minutes / 60);
                const remainingMinutes = minutes % 60;

                return `${hours}h ${remainingMinutes}m`;
            }

            if (minutes > 0) {
                return `${minutes}m ${remainingSeconds}s`;
            }

            return `${remainingSeconds}s`;
        }

        // Populate session records

        sessions.forEach(session => {

            const row = document.createElement("tr");

            const startDate = session.started_at
                ? new Date(session.started_at)
                : null;

            const dateText = startDate && !isNaN(startDate)
                ? startDate.toLocaleDateString()
                : "--";

            const timeText = startDate && !isNaN(startDate)
                ? startDate.toLocaleTimeString()
                : "--";

            const values = [
                session.id ?? "--",
                dateText,
                timeText,
                formatDuration(session.duration_seconds),
                session.stress_label || "Not available",
                session.status || "Unknown"
            ];

            values.forEach(value => {

                const cell = document.createElement("td");

                cell.textContent = value;

                row.appendChild(cell);
            });

            tableBody.appendChild(row);
        });

        message.textContent =
            "Monitoring history loaded successfully.";

        console.log("History loaded:", sessions.length, "sessions");

    } catch (error) {

        console.error("History loading error:", error);

        tableBody.replaceChildren();

        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 6;
        cell.textContent = "Unable to load monitoring history.";

        row.appendChild(cell);
        tableBody.appendChild(row);

        message.textContent =
            "Could not connect to the session history service.";
    }
}


// Manual refresh button

if (refreshHistoryBtn) {

    refreshHistoryBtn.addEventListener("click", () => {
        loadHistory();
    });

}
// ==========================================
// REPORTS - SESSION DATA INTEGRATION
// ==========================================

async function loadReportSessionData() {

    try {

        const response = await fetch("/api/sessions/history");

        if (!response.ok) {
            throw new Error("Unable to load report session data.");
        }

        const data = await response.json();
        const sessions = data.sessions || [];

        const total = sessions.length;

        const completed = sessions.filter(
            s => s.status === "completed"
        ).length;

        const active = sessions.filter(
            s => s.status === "active"
        ).length;

        const noStress = sessions.filter(
            s => s.stress_label === "No Stress"
        ).length;

        const lowStress = sessions.filter(
            s => s.stress_label === "Low Stress"
        ).length;

        const highStress = sessions.filter(
            s => s.stress_label === "High Stress"
        ).length;

        document.getElementById("reportTotalSessions").textContent = total;

        document.getElementById("reportCompletedSessions").textContent =
            completed;

        document.getElementById("reportActiveSessions").textContent =
            active;

        document.getElementById("reportNoStress").textContent = noStress;

        document.getElementById("reportLowStress").textContent = lowStress;

        document.getElementById("reportHighStress").textContent = highStress;

        document.getElementById("reportStressMessage").textContent =
            total === 0
                ? "No monitoring sessions have been recorded yet."
                : "Distribution is calculated from sessions with available stress predictions.";

        console.log("Report session data loaded.");

    } catch (error) {

        console.error("Report session error:", error);

        document.getElementById("reportGeneratedMessage").textContent =
            "Unable to retrieve monitoring session data.";
    }
}
// ==========================================
// REPORTS - EEG MODEL INTEGRATION
// ==========================================

async function loadReportEegData() {

    try {

        const response = await fetch("/api/eeg/results");

        if (!response.ok) {
            throw new Error("Unable to load EEG evaluation.");
        }

        const data = await response.json();

        document.getElementById("reportEegAccuracy").textContent =
            (data.test_accuracy * 100).toFixed(2) + "%";

        document.getElementById("reportEegBalanced").textContent =
            (data.balanced_accuracy * 100).toFixed(2) + "%";

        document.getElementById("reportEegF1").textContent =
            (data.macro_f1 * 100).toFixed(2) + "%";

        console.log("EEG report metrics loaded.");

    } catch (error) {

        console.error("EEG report error:", error);

        document.getElementById("reportEegAccuracy").textContent = "--";
        document.getElementById("reportEegBalanced").textContent = "--";
        document.getElementById("reportEegF1").textContent = "--";
    }
}


// ==========================================
// EEG DASHBOARD - API INTEGRATION
// ==========================================

let eegDashboardLoaded = false;

async function loadEegDashboardData() {
    if (eegDashboardLoaded) return;

    try {
        const response = await fetch("/api/eeg/results");

        if (!response.ok) {
            throw new Error("Unable to load EEG results");
        }

        const data = await response.json();

        // Populate class-wise performance table
        const eegTables = document.querySelectorAll(
            "#eegView .eeg-table tbody"
        );

        if (eegTables.length >= 1) {
            const classBody = eegTables[0];
            classBody.replaceChildren();

            data.class_metrics.forEach(item => {
                const row = document.createElement("tr");

                const values = [
                    item.class,
                    (item.precision * 100).toFixed(2) + "%",
                    (item.recall * 100).toFixed(2) + "%",
                    (item.f1 * 100).toFixed(2) + "%",
                    item.support
                ];

                values.forEach(value => {
                    const cell = document.createElement("td");
                    cell.textContent = value;
                    row.appendChild(cell);
                });

                classBody.appendChild(row);
            });
        }

        // Populate participant performance table
        if (eegTables.length >= 2) {
            const participantBody = eegTables[1];
            participantBody.replaceChildren();

            data.participant_performance.forEach(item => {
                const row = document.createElement("tr");

                const values = [
                    item.subject,
                    item.recordings,
                    (item.accuracy * 100).toFixed(2) + "%",
                    (item.macro_f1 * 100).toFixed(2) + "%"
                ];

                values.forEach(value => {
                    const cell = document.createElement("td");
                    cell.textContent = value;
                    row.appendChild(cell);
                });

                participantBody.appendChild(row);
            });
        }

        // Draw training history chart
        drawEegTrainingChart(data.training_history);

        eegDashboardLoaded = true;

        console.log("EEG dashboard data loaded successfully.");

    } catch (error) {
        console.error("EEG dashboard error:", error);

        const description = document.querySelector(
            "#eegView .eeg-chart-description"
        );

        if (description) {
            description.textContent =
                "Unable to load EEG training results. Check the backend API.";
        }
    }
}


// ==========================================
// EEG TRAINING CHART
// ==========================================

function drawEegTrainingChart(history) {
    const svg = document.getElementById("eegTrainingChart");

    if (!svg || !history || history.length === 0) return;

    const namespace = "http://www.w3.org/2000/svg";

    svg.replaceChildren();

    const width = 760;
    const height = 300;

    const left = 55;
    const right = 25;
    const top = 25;
    const bottom = 45;

    const plotWidth = width - left - right;
    const plotHeight = height - top - bottom;

    const maxValue = 0.7;

    const x = epoch =>
        left + ((epoch - 1) / (history.length - 1)) * plotWidth;

    const y = value =>
        top + plotHeight - (value / maxValue) * plotHeight;

    function addElement(tag, attributes, content = "") {
        const element = document.createElementNS(namespace, tag);

        Object.entries(attributes).forEach(([key, value]) => {
            element.setAttribute(key, value);
        });

        if (content !== "") {
            element.textContent = content;
        }

        svg.appendChild(element);

        return element;
    }

    // Horizontal grid lines and y-axis labels
    for (let value = 0; value <= 0.6; value += 0.1) {
        const position = y(value);

        addElement("line", {
            x1: left,
            y1: position,
            x2: width - right,
            y2: position,
            stroke: "#d8d5cf",
            "stroke-width": 1
        });

        addElement("text", {
            x: left - 12,
            y: position + 4,
            "text-anchor": "end",
            fill: "#666",
            "font-size": 11
        }, value.toFixed(1));
    }

    // X-axis labels
    history.forEach(item => {
        addElement("text", {
            x: x(item.epoch),
            y: height - 15,
            "text-anchor": "middle",
            fill: "#666",
            "font-size": 10
        }, item.epoch);
    });

    // Axis titles
    addElement("text", {
        x: width / 2,
        y: height - 2,
        "text-anchor": "middle",
        fill: "#555",
        "font-size": 11
    }, "Training Epoch");

    // Highlight best epoch
    const bestEpoch = history.reduce((best, item) =>
        item.val_macro_f1 > best.val_macro_f1 ? item : best
    );

    addElement("line", {
        x1: x(bestEpoch.epoch),
        y1: top,
        x2: x(bestEpoch.epoch),
        y2: top + plotHeight,
        stroke: "#777",
        "stroke-width": 1,
        "stroke-dasharray": "4 4"
    });

    function drawLine(key, color) {
        const points = history.map(item =>
            `${x(item.epoch)},${y(item[key])}`
        ).join(" ");

        addElement("polyline", {
            points: points,
            fill: "none",
            stroke: color,
            "stroke-width": 2.5,
            "stroke-linejoin": "round",
            "stroke-linecap": "round"
        });

        history.forEach(item => {
            addElement("circle", {
                cx: x(item.epoch),
                cy: y(item[key]),
                r: 3.5,
                fill: color
            });
        });
    }

    // Validation accuracy and validation macro F1
    drawLine("val_accuracy", "#d66a42");
    drawLine("val_macro_f1", "#527b5b");

    // Best epoch marker
    addElement("circle", {
        cx: x(bestEpoch.epoch),
        cy: y(bestEpoch.val_macro_f1),
        r: 6,
        fill: "#527b5b",
        stroke: "#fff",
        "stroke-width": 2
    });

    console.log(
        "EEG training chart rendered. Best epoch:",
        bestEpoch.epoch
    );
}


// Load the EEG results when the dashboard opens
loadEegDashboardData();
// ==========================================
// PRINT REPORT
// ==========================================

const printReportBtn = document.getElementById("printReportBtn");

if (printReportBtn) {

    printReportBtn.addEventListener("click", async () => {

        // Refresh report data before printing
        await loadReportSessionData();
        await loadReportEegData();

        // Allow updated values to render
        window.print();

    });

}
});

// MAS AUDIOVISUAL CNN DEMONSTRATION
document.addEventListener("DOMContentLoaded", () => {
    const button = document.getElementById("masPredictBtn");
    if (!button) return;

    const get = id => document.getElementById(id);

    const show = (id, value) => {
        get(id).textContent = value;
    };

    button.addEventListener("click", async () => {
        const sampleId = get("masSampleSelect").value;

        button.disabled = true;
        show("masMessage", "Analyzing audiovisual sample...");
        show("masModelStatus", "RUNNING");

        try {
            const response = await fetch(
                `/api/mas/predict/${encodeURIComponent(sampleId)}`
            );

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || data.message || `HTTP ${response.status}`);
            }

            const probabilities = data.probabilities || {};
            const noStress = Number(probabilities["No Stress"] || 0);
            const stress = Number(
                probabilities["Joint Facial + Prosodic Stress Cue"] || 0
            );

            show("masPredictedLabel", data.predicted_label || "--");
            show("masConfidence", `${(Number(data.confidence) * 100).toFixed(2)}%`);
            show("masReferenceLabel", data.reference_label || "--");
            show("masDevice", data.device || "--");
            show("masNoStress", `${(noStress * 100).toFixed(2)}%`);
            show("masStress", `${(stress * 100).toFixed(2)}%`);

            get("masNoStressBar").style.width = `${noStress * 100}%`;
            get("masStressBar").style.width = `${stress * 100}%`;

            const matched = data.predicted_label === data.reference_label;
            show(
                "masComparison",
                matched
                    ? "Prediction matches the dataset reference label."
                    : "Prediction differs from the dataset reference label."
            );

            show("masMessage", `Analysis completed for ${data.sample_id}.`);
            show("masModelStatus", "COMPLETED");

        } catch (error) {
            show("masMessage", `Analysis failed: ${error.message}`);
            show("masModelStatus", "ERROR");
        } finally {
            button.disabled = false;
        }
    });
});





/* ISTI_DASHBOARD_INTEGRATION */
(function () {
    async function loadISTIResults() {
        const eegView = document.getElementById("eegView");
        if (!eegView) return;

        let panel = document.getElementById("istiIntegrationPanel");

        if (!panel) {
            panel = document.createElement("div");
            panel.id = "istiIntegrationPanel";
            panel.className = "panel eeg-panel";
            panel.style.cssText =
                "margin:20px 0;padding:22px;border-radius:12px;";

            panel.innerHTML = `
                <div class="panel-heading">
                    <h3>STRESSNET ISTI CLASSIFICATION</h3>
                    <span class="module-tag">ISTI DATASET</span>
                </div>
                <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:15px;margin:20px 0;">
                    <div class="stat-card" style="padding:16px;">
                        <span>NO STRESS</span>
                        <h2 id="istiNoStress">--</h2>
                        <span id="istiNoStressMean">Mean: --</span>
                    </div>
                    <div class="stat-card" style="padding:16px;">
                        <span>LOW STRESS</span>
                        <h2 id="istiLowStress">--</h2>
                        <span id="istiLowStressMean">Mean: --</span>
                    </div>
                    <div class="stat-card" style="padding:16px;">
                        <span>HIGH STRESS</span>
                        <h2 id="istiHighStress">--</h2>
                        <span id="istiHighStressMean">Mean: --</span>
                    </div>
                </div>
                <div style="overflow-x:auto;">
                    <table style="width:100%;border-collapse:collapse;">
                        <thead>
                            <tr>
                                <th>CLASS</th>
                                <th>OBSERVATIONS</th>
                                <th>MEAN ISTI</th>
                                <th>MINIMUM</th>
                                <th>MAXIMUM</th>
                            </tr>
                        </thead>
                        <tbody id="istiClassTable">
                            <tr><td colspan="5">Loading...</td></tr>
                        </tbody>
                    </table>
                </div>
                <p id="istiStatus" style="margin-top:15px;">Loading ISTI results...</p>
            `;

            eegView.appendChild(panel);
        }

        const status = document.getElementById("istiStatus");

        try {
            const response = await fetch("/api/eeg/isti-summary");
            const data = await response.json();

            if (!response.ok || !data.success) {
                throw new Error(data.error || "Unable to load ISTI results");
            }

            const ids = [
                ["istiNoStress", "istiNoStressMean"],
                ["istiLowStress", "istiLowStressMean"],
                ["istiHighStress", "istiHighStressMean"]
            ];

            data.classes.forEach((item, index) => {
                document.getElementById(ids[index][0]).textContent =
                    item.observations;

                document.getElementById(ids[index][1]).textContent =
                    "Mean: " + item.mean;
            });

            document.getElementById("istiClassTable").innerHTML =
                data.classes.map(item => `
                    <tr>
                        <td>${item.label}</td>
                        <td>${item.observations}</td>
                        <td>${item.mean}</td>
                        <td>${item.minimum}</td>
                        <td>${item.maximum}</td>
                    </tr>
                `).join("");

            status.textContent =
                "Successfully loaded " + data.total_observations +
                " ISTI observations across three groups.";

        } catch (error) {
            status.textContent = "ISTI loading failed: " + error.message;
            console.error("ISTI integration:", error);
        }
    }

    document.addEventListener("DOMContentLoaded", loadISTIResults);
    window.addEventListener("load", loadISTIResults);
})();


// SAM40 EEG monitoring result
async function runMonitoringEEG() {
    const prediction = document.getElementById("eegMonitoringPrediction");
    const confidence = document.getElementById("eegMonitoringConfidence");
    const agreement = document.getElementById("eegMonitoringAgreement");

    if (prediction) prediction.textContent = "Running EEG SVM...";
    if (confidence) confidence.textContent = "Calculating prediction...";

    try {
        const response = await fetch("/api/eeg/monitor", {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "EEG inference failed");
        }

        if (prediction) prediction.textContent = data.label;
        if (confidence) {
            confidence.textContent = data.confidence_available
                ? "Model confidence: " + data.confidence + "%"
                : "Confidence: not calibrated for this SVM";
        }

        if (agreement) {
            agreement.textContent =
                "EEG result is separate from live facial and voice monitoring.";
        }

        window.latestEEGPrediction = data.label;

        console.log("SAM40 EEG CNN result:", data);

    } catch (error) {
        if (prediction) prediction.textContent = "EEG unavailable";
        if (confidence) confidence.textContent = error.message;
        if (agreement) agreement.textContent = "EEG inference could not be completed.";
        console.error("EEG monitoring error:", error);
    }
}
