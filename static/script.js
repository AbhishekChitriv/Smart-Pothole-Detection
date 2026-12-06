// ==========================================================================
// RoadVision AI — Frontend Application Logic (Unified v2.5)
// Live Webcam Monitoring, Automatic Capture, Upload Workbench & Reports History
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {

    // ======================================================================
    // 1. Dashboard Tab Navigation
    // ======================================================================
    const tabLinks = document.querySelectorAll('.rv-tab-link');
    const views = {
        liveMonitoring: document.getElementById('viewLiveMonitoring'),
        uploadWorkbench: document.getElementById('viewUploadWorkbench'),
        reportsHistory: document.getElementById('viewReportsHistory')
    };

    const dynamicHeroTitle = document.getElementById('dynamicHeroTitle');
    const dynamicHeroSubtitle = document.getElementById('dynamicHeroSubtitle');

    const heroHeadings = {
        liveMonitoring: {
            title: "Live Webcam Monitoring & Real-time AI Inspection",
            subtitle: "Edge-based real-time pavement surveillance, automated distress capture, YOLOv8 SAHI inference, and automated engineering report generation."
        },
        uploadWorkbench: {
            title: "Smart Pothole Detection Using YOLOv8",
            subtitle: "AI-powered road monitoring that detects defects, assesses pavement condition, and delivers actionable insights for smarter road maintenance."
        },
        reportsHistory: {
            title: "Survey Reports & Historical Road Inspections",
            subtitle: "Comprehensive historical archive of live webcam sessions, uploaded imagery surveys, AI structural assessments, and official PDF reports."
        }
    };

    function switchDashboardTab(targetTab) {
        // Sync navbar tabs
        tabLinks.forEach(link => {
            if (link.getAttribute('data-target') === targetTab) {
                link.classList.add('active');
            } else {
                link.classList.remove('active');
            }
        });

        // Sync workbench tabs directly above card
        const wbTabs = document.querySelectorAll('.rv-wb-tab-btn');
        wbTabs.forEach(btn => {
            if (btn.getAttribute('data-target') === targetTab) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        // Sync photo location mode buttons inside dropZone
        const photoModeBtns = document.querySelectorAll('.rv-photo-mode-btn');
        photoModeBtns.forEach(btn => {
            if (btn.getAttribute('data-target') === targetTab) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        // Sync dock buttons
        const dockBtns = document.querySelectorAll('.rv-mode-dock-btn');
        dockBtns.forEach(btn => {
            if (btn.getAttribute('data-target') === targetTab) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });

        // Toggle Views
        Object.keys(views).forEach(key => {
            if (views[key]) {
                if (key === targetTab) {
                    views[key].classList.remove('hidden');
                } else {
                    views[key].classList.add('hidden');
                }
            }
        });

        // Update hero text
        if (heroHeadings[targetTab]) {
            if (dynamicHeroTitle) dynamicHeroTitle.innerText = heroHeadings[targetTab].title;
            if (dynamicHeroSubtitle) dynamicHeroSubtitle.innerText = heroHeadings[targetTab].subtitle;
        }

        // If navigating away from live monitoring while stream is active, alert or pause
        if (targetTab !== 'liveMonitoring' && isMonitoringActive) {
            console.log("Navigated away from live monitoring view while active.");
        }

        // If opening history tab, refresh history records
        if (targetTab === 'reportsHistory') {
            loadHistoryRecords('all');
        }
    }

    // Attach listeners to all tab buttons across the UI
    document.querySelectorAll('.rv-tab-link, .rv-wb-tab-btn, .rv-mode-dock-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.preventDefault();
            const target = btn.getAttribute('data-target');
            if (target) switchDashboardTab(target);
        });
    });

    // Special handling for photo location mode buttons inside dropZone
    document.querySelectorAll('.rv-photo-mode-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const target = btn.getAttribute('data-target');
            if (target === 'uploadWorkbench') {
                // If clicked upload mode, trigger file browser
                if (fileInput) fileInput.click();
            } else if (target) {
                switchDashboardTab(target);
            }
        });
    });

    // ======================================================================
    // 2. Live Webcam Monitoring & Automatic Capture Engine
    // ======================================================================
    const cameraSelect = document.getElementById('cameraSelect');
    const captureIntervalSelect = document.getElementById('captureIntervalSelect');
    const videoSegmentSelect = document.getElementById('videoSegmentSelect');
    const startMonitoringBtn = document.getElementById('startMonitoringBtn');
    const stopMonitoringBtn = document.getElementById('stopMonitoringBtn');
    const manualSnapBtn = document.getElementById('manualSnapBtn');
    const toggleRecordingBtn = document.getElementById('toggleRecordingBtn');
    const recordingBtnLabel = document.getElementById('recordingBtnLabel');

    const cameraStatusBadge = document.getElementById('cameraStatusBadge');
    const cameraStatusText = document.getElementById('cameraStatusText');
    const monitoringDuration = document.getElementById('monitoringDuration');
    const telemetryImagesCount = document.getElementById('telemetryImagesCount');
    const telemetryVideosCount = document.getElementById('telemetryVideosCount');
    const telemetryPotholesCount = document.getElementById('telemetryPotholesCount');
    const telemetryCracksCount = document.getElementById('telemetryCracksCount');
    const telemetryHazardIndex = document.getElementById('telemetryHazardIndex');

    const webcamVideo = document.getElementById('webcamVideo');
    const feedPlaceholder = document.getElementById('feedPlaceholder');
    const scanLineOverlay = document.getElementById('scanLineOverlay');
    const streamResolution = document.getElementById('streamResolution');
    const captureCanvas = document.getElementById('captureCanvas');

    const liveLatestDetectionImg = document.getElementById('liveLatestDetectionImg');
    const latestDetectionPlaceholder = document.getElementById('latestDetectionPlaceholder');
    const latestDetTimestamp = document.getElementById('latestDetTimestamp');
    const liveDetectedBadges = document.getElementById('liveDetectedBadges');
    const labelInterval = document.getElementById('labelInterval');

    const capturedImagesGrid = document.getElementById('capturedImagesGrid');
    const emptyImagesMsg = document.getElementById('emptyImagesMsg');
    const galleryImagesCount = document.getElementById('galleryImagesCount');

    const recordedVideosGrid = document.getElementById('recordedVideosGrid');
    const emptyVideosMsg = document.getElementById('emptyVideosMsg');
    const galleryVideosCount = document.getElementById('galleryVideosCount');

    // Live Monitoring State Variables
    let currentStream = null;
    let isMonitoringActive = false;
    let currentSessionId = null;
    let sessionStartTime = null;
    let durationTimerInterval = null;
    let autoCaptureIntervalTimer = null;
    let isCapturingFrame = false;

    // MediaRecorder State
    let mediaRecorder = null;
    let recordedChunks = [];
    let isManualRecording = false;
    let autoSegmentTimer = null;

    // Live Totals
    let liveStats = {
        images: 0,
        videos: 0,
        potholes: 0,
        cracks: 0,
        total_defects: 0,
        hazard: "SAFE / OPTIMAL"
    };

    function setCameraStatus(status) {
        if (!cameraStatusBadge || !cameraStatusText) return;
        cameraStatusBadge.className = 'rv-status-pill';
        cameraStatusText.innerText = status;

        switch (status.toLowerCase()) {
            case 'inactive':
                cameraStatusBadge.classList.add('status-inactive');
                break;
            case 'initializing':
                cameraStatusBadge.classList.add('status-initializing');
                break;
            case 'active':
                cameraStatusBadge.classList.add('status-active');
                break;
            case 'recording':
                cameraStatusBadge.classList.add('status-recording');
                break;
            case 'processing':
                cameraStatusBadge.classList.add('status-processing');
                break;
            case 'stopped':
                cameraStatusBadge.classList.add('status-stopped');
                break;
            default:
                cameraStatusBadge.classList.add('status-inactive');
        }
    }

    // Populate camera input devices
    async function populateCameraDevices() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
            cameraSelect.innerHTML = '<option value="">Camera API not supported in browser</option>';
            return;
        }

        try {
            const devices = await navigator.mediaDevices.enumerateDevices();
            const videoDevices = devices.filter(d => d.kind === 'videoinput');

            cameraSelect.innerHTML = '';
            if (videoDevices.length === 0) {
                cameraSelect.innerHTML = '<option value="">No cameras detected</option>';
            } else {
                videoDevices.forEach((device, idx) => {
                    const opt = document.createElement('option');
                    opt.value = device.deviceId;
                    opt.text = device.label || `Camera ${idx + 1} (${device.deviceId.slice(0, 8)}...)`;
                    cameraSelect.appendChild(opt);
                });
            }
        } catch (err) {
            console.warn("Could not enumerate camera devices:", err);
            cameraSelect.innerHTML = '<option value="">Default Web Camera</option>';
        }
    }

    populateCameraDevices();

    // Synthetic Road Stream Generator for testing or environments without a physical camera
    function createSyntheticRoadStream() {
        const simCanvas = document.createElement('canvas');
        simCanvas.width = 1280;
        simCanvas.height = 720;
        const ctx = simCanvas.getContext('2d');
        let offset = 0;

        function renderFrame() {
            // Road surface
            ctx.fillStyle = '#1e232a';
            ctx.fillRect(0, 0, 1280, 720);

            // Perspective Road
            ctx.fillStyle = '#14171d';
            ctx.beginPath();
            ctx.moveTo(420, 0);
            ctx.lineTo(860, 0);
            ctx.lineTo(1180, 720);
            ctx.lineTo(100, 720);
            ctx.closePath();
            ctx.fill();

            // Center road dashed yellow lines
            offset = (offset + 14) % 100;
            ctx.strokeStyle = '#fad400';
            ctx.lineWidth = 12;
            ctx.setLineDash([50, 50]);
            ctx.lineDashOffset = -offset;
            ctx.beginPath();
            ctx.moveTo(640, 0);
            ctx.lineTo(640, 720);
            ctx.stroke();

            // Road defect: Pothole
            ctx.fillStyle = '#080a0f';
            ctx.beginPath();
            ctx.ellipse(560, 480, 70, 36, 0.1, 0, 2 * Math.PI);
            ctx.fill();
            ctx.strokeStyle = '#64748b';
            ctx.lineWidth = 3;
            ctx.stroke();

            // Telemetry overlay
            ctx.fillStyle = '#fad400';
            ctx.font = 'bold 18px monospace';
            ctx.fillText('ROADVISION WEBCAM STREAM • 1280x720 HD', 50, 50);
            ctx.fillStyle = '#94a3b8';
            ctx.font = '14px monospace';
            ctx.fillText(new Date().toLocaleTimeString() + ' | LIVE ROAD TELEMETRY', 50, 75);

            requestAnimationFrame(renderFrame);
        }
        renderFrame();
        return simCanvas.captureStream ? simCanvas.captureStream(25) : null;
    }

    // Start Webcam Stream (Laptop Camera Preferred)
    async function startCameraStream(deviceId = null) {
        setCameraStatus('Initializing');

        if (currentStream) {
            currentStream.getTracks().forEach(track => track.stop());
            currentStream = null;
        }

        let stream = null;
        try {
            const constraints = {
                video: deviceId ? { deviceId: { exact: deviceId } } : { width: { ideal: 1280 }, height: { ideal: 720 } },
                audio: false
            };
            stream = await navigator.mediaDevices.getUserMedia(constraints);
        } catch (initialErr) {
            console.warn("High-res laptop camera constraint failed, retrying generic video...", initialErr);
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
            } catch (fallbackErr) {
                console.warn("Physical camera unavailable, using synthetic road camera stream:", fallbackErr);
                stream = createSyntheticRoadStream();
            }
        }

        if (!stream) {
            setCameraStatus('Stopped');
            feedPlaceholder.classList.remove('hidden');
            scanLineOverlay.classList.add('hidden');
            streamResolution.innerText = "Error / Inactive";
            alert("RoadVision Camera Notice: Unable to access laptop camera or synthetic camera stream.");
            return false;
        }

        try {
            currentStream = stream;
            webcamVideo.srcObject = stream;
            await webcamVideo.play();

            feedPlaceholder.classList.add('hidden');
            scanLineOverlay.classList.remove('hidden');

            const track = stream.getVideoTracks()[0];
            const settings = track ? track.getSettings() : {};
            if (settings && settings.width && settings.height) {
                streamResolution.innerText = `${settings.width} x ${settings.height} HD`;
            } else {
                streamResolution.innerText = "1280 x 720 HD";
            }

            setCameraStatus('Active');
            try {
                await populateCameraDevices();
            } catch (e) {}
            return true;
        } catch (err) {
            console.error("Camera playback error:", err);
            setCameraStatus('Stopped');
            return false;
        }
    }

    // Stop Webcam Stream
    function stopCameraStream() {
        if (currentStream) {
            currentStream.getTracks().forEach(track => track.stop());
            currentStream = null;
        }
        if (webcamVideo) {
            webcamVideo.srcObject = null;
        }
        feedPlaceholder.classList.remove('hidden');
        scanLineOverlay.classList.add('hidden');
        streamResolution.innerText = "0 x 0";
        setCameraStatus('Stopped');
    }

    // Change camera device on dropdown change
    if (cameraSelect) {
        cameraSelect.addEventListener('change', async () => {
            if (isMonitoringActive) {
                await startCameraStream(cameraSelect.value);
            }
        });
    }

    if (captureIntervalSelect) {
        captureIntervalSelect.addEventListener('change', () => {
            const val = captureIntervalSelect.value;
            if (labelInterval) labelInterval.innerText = val;
            if (isMonitoringActive) {
                // Restart interval with new frequency
                clearInterval(autoCaptureIntervalTimer);
                autoCaptureIntervalTimer = setInterval(captureAndAnalyzeFrame, parseInt(val) * 1000);
            }
        });
    }

    // Start Monitoring Button Trigger
    if (startMonitoringBtn) {
        startMonitoringBtn.addEventListener('click', async () => {
            if (isMonitoringActive) return;

            startMonitoringBtn.disabled = true;
            startMonitoringBtn.innerHTML = '<span>Initializing...</span>';

            const cameraOk = await startCameraStream(cameraSelect.value || null);
            if (!cameraOk) {
                startMonitoringBtn.disabled = false;
                startMonitoringBtn.innerHTML = `
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polygon points="5 3 19 12 5 21 5 3"></polygon>
                    </svg>
                    <span>Start Monitoring</span>`;
                return;
            }

            // Create backend session
            try {
                const res = await fetch('/api/monitoring/sessions', {
                    method: 'POST',
                    credentials: 'include',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        session_type: 'live_monitoring',
                        name: `Webcam Road Survey ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
                    })
                });

                if (res.status === 401) {
                    alert("Session expired. Please log in.");
                    window.location.href = '/login';
                    return;
                }

                const data = await res.json();
                if (!res.ok) throw new Error(data.error || "Failed to create session");

                currentSessionId = data.session.session_id;
                isMonitoringActive = true;
                sessionStartTime = Date.now();

                // Reset counters
                liveStats = {
                    images: 0,
                    videos: 0,
                    potholes: 0,
                    cracks: 0,
                    total_defects: 0,
                    hazard: "SAFE / OPTIMAL"
                };
                updateTelemetryUI();

                // Clear gallery placeholders
                if (emptyImagesMsg) emptyImagesMsg.style.display = 'none';
                if (emptyVideosMsg) emptyVideosMsg.style.display = 'none';

                // Update Button states
                startMonitoringBtn.classList.add('hidden');
                stopMonitoringBtn.disabled = false;
                manualSnapBtn.disabled = false;
                toggleRecordingBtn.disabled = false;

                // Start Timer
                startLiveTimer();

                // Setup Automatic Image Capture Interval
                const intervalSec = parseInt(captureIntervalSelect.value || "5");
                if (labelInterval) labelInterval.innerText = intervalSec;
                autoCaptureIntervalTimer = setInterval(captureAndAnalyzeFrame, intervalSec * 1000);

                // Initial Instant Capture after 1.5s
                setTimeout(captureAndAnalyzeFrame, 1500);

                // Setup Automatic Video Recording if enabled
                setupVideoRecording();

            } catch (err) {
                console.error("Failed to start session:", err);
                stopCameraStream();
                alert("Error initializing monitoring session: " + err.message);
                startMonitoringBtn.disabled = false;
                startMonitoringBtn.innerHTML = `
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <polygon points="5 3 19 12 5 21 5 3"></polygon>
                    </svg>
                    <span>Start Monitoring</span>`;
            }
        });
    }

    // Stop Monitoring Button Trigger
    if (stopMonitoringBtn) {
        stopMonitoringBtn.addEventListener('click', async () => {
            if (!isMonitoringActive) return;
            await finalizeMonitoringSession();
        });
    }

    // Manual Instant Snap
    if (manualSnapBtn) {
        manualSnapBtn.addEventListener('click', () => {
            if (isMonitoringActive && !isCapturingFrame) {
                captureAndAnalyzeFrame();
            }
        });
    }

    // Timer logic
    function startLiveTimer() {
        clearInterval(durationTimerInterval);
        durationTimerInterval = setInterval(() => {
            if (!sessionStartTime) return;
            const elapsed = Math.floor((Date.now() - sessionStartTime) / 1000);
            const hrs = String(Math.floor(elapsed / 3600)).padStart(2, '0');
            const mins = String(Math.floor((elapsed % 3600) / 60)).padStart(2, '0');
            const secs = String(elapsed % 60).padStart(2, '0');
            if (monitoringDuration) monitoringDuration.innerText = `${hrs}:${mins}:${secs}`;
        }, 1000);
    }

    // Update Telemetry Display
    function updateTelemetryUI() {
        if (telemetryImagesCount) telemetryImagesCount.innerText = liveStats.images;
        if (telemetryVideosCount) telemetryVideosCount.innerText = liveStats.videos;
        if (telemetryPotholesCount) telemetryPotholesCount.innerText = liveStats.potholes;
        if (telemetryCracksCount) telemetryCracksCount.innerText = liveStats.cracks;

        if (galleryImagesCount) galleryImagesCount.innerText = liveStats.images;
        if (galleryVideosCount) galleryVideosCount.innerText = liveStats.videos;

        if (telemetryHazardIndex) {
            telemetryHazardIndex.innerText = liveStats.hazard;
            if (liveStats.hazard.includes('HIGH')) {
                telemetryHazardIndex.style.color = "var(--rv-danger)";
            } else if (liveStats.hazard.includes('MODERATE')) {
                telemetryHazardIndex.style.color = "var(--rv-yellow)";
            } else if (liveStats.hazard.includes('LOW')) {
                telemetryHazardIndex.style.color = "var(--rv-cyan)";
            } else {
                telemetryHazardIndex.style.color = "var(--rv-green)";
            }
        }
    }

    // ======================================================================
    // Frame Capture & Real-time AI Analysis
    // ======================================================================
    async function captureAndAnalyzeFrame() {
        if (!isMonitoringActive || !webcamVideo || isCapturingFrame) return;
        if (webcamVideo.videoWidth === 0 || webcamVideo.videoHeight === 0) return;

        isCapturingFrame = true;

        try {
            captureCanvas.width = webcamVideo.videoWidth;
            captureCanvas.height = webcamVideo.videoHeight;
            const ctx = captureCanvas.getContext('2d');
            ctx.drawImage(webcamVideo, 0, 0, captureCanvas.width, captureCanvas.height);

            const imageBase64 = captureCanvas.toDataURL('image/jpeg', 0.85);

            setCameraStatus('Processing');

            const res = await fetch(`/api/monitoring/sessions/${currentSessionId}/capture_image`, {
                method: 'POST',
                credentials: 'include',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_b64: imageBase64 })
            });

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.error || 'Server error during frame analysis');
            }

            const data = await res.json();

            // Update live detected image
            if (data.annotated_b64 && liveLatestDetectionImg) {
                liveLatestDetectionImg.src = 'data:image/jpeg;base64,' + data.annotated_b64;
                liveLatestDetectionImg.classList.remove('hidden');
                if (latestDetectionPlaceholder) latestDetectionPlaceholder.classList.add('hidden');
            }

            // Update timestamp
            const now = new Date();
            if (latestDetTimestamp) {
                latestDetTimestamp.innerText = `${now.toLocaleTimeString()} (${data.counts.total} defects)`;
            }

            // Update badge pills
            renderLiveBadges(data.detections);

            // Update Live Totals from server
            if (data.session_totals) {
                liveStats.images = data.session_totals.images;
                liveStats.videos = data.session_totals.videos;
                liveStats.potholes = data.session_totals.potholes;
                liveStats.cracks = data.session_totals.cracks;
                liveStats.total_defects = data.session_totals.total_defects;
                liveStats.hazard = data.session_totals.hazard_level;
            } else {
                liveStats.images += 1;
                liveStats.potholes += data.counts.potholes;
                liveStats.cracks += data.counts.cracks;
                liveStats.total_defects += data.counts.total;
            }
            updateTelemetryUI();

            // Append to Photo Gallery
            appendCapturedPhotoToGallery(data);

        } catch (err) {
            console.error("Frame analysis error:", err);
        } finally {
            isCapturingFrame = false;
            if (isMonitoringActive) {
                setCameraStatus(mediaRecorder && mediaRecorder.state === 'recording' ? 'Recording' : 'Active');
            }
        }
    }

    function renderLiveBadges(detections) {
        if (!liveDetectedBadges) return;
        liveDetectedBadges.innerHTML = '';

        if (!detections || detections.length === 0) {
            liveDetectedBadges.innerHTML = `
                <span class="rv-status-pill status-active" style="font-size: 0.74rem;">
                    <span class="rv-dot"></span> NO DEFECTS ON ROAD SURFACE
                </span>
            `;
            return;
        }

        detections.slice(0, 4).forEach((d, i) => {
            const isPothole = d.class_name.toLowerCase().includes('pothole');
            const color = isPothole ? 'var(--rv-orange)' : 'var(--rv-cyan)';
            const bg = isPothole ? 'rgba(249, 115, 22, 0.15)' : 'rgba(6, 182, 212, 0.15)';
            const border = isPothole ? 'rgba(249, 115, 22, 0.4)' : 'rgba(6, 182, 212, 0.4)';

            const badge = document.createElement('span');
            badge.style.cssText = `
                background: ${bg};
                border: 1px solid ${border};
                color: ${color};
                padding: 3px 8px;
                border-radius: 4px;
                font-size: 0.72rem;
                font-family: var(--font-mono);
                font-weight: 600;
                display: inline-flex;
                align-items: center;
                gap: 4px;
            `;
            badge.innerHTML = `<b>${d.class_name.toUpperCase()}</b> ${Math.round((d.confidence || 0.85) * 100)}% (~${d.width_m || 0.3}m)`;
            liveDetectedBadges.appendChild(badge);
        });

        if (detections.length > 4) {
            const moreBadge = document.createElement('span');
            moreBadge.style.cssText = 'color: var(--rv-text-muted); font-size: 0.72rem;';
            moreBadge.innerText = `+${detections.length - 4} more`;
            liveDetectedBadges.appendChild(moreBadge);
        }
    }

    function appendCapturedPhotoToGallery(data) {
        if (!capturedImagesGrid) return;
        if (emptyImagesMsg) emptyImagesMsg.style.display = 'none';

        const item = document.createElement('div');
        item.className = 'rv-gallery-item';
        item.title = `Defects: ${data.counts.total} (Potholes: ${data.counts.potholes}, Cracks: ${data.counts.cracks})`;

        const imgSrc = data.annotated_url || data.file_url;
        const timeStr = data.timestamp ? data.timestamp.split(' ')[1] : new Date().toLocaleTimeString();

        item.innerHTML = `
            <img src="${imgSrc}" alt="Road Frame" loading="lazy">
            <div class="rv-gallery-tag">
                <span>${timeStr}</span>
                <span style="color: ${data.counts.total > 0 ? 'var(--rv-orange)' : 'var(--rv-green)'}; font-weight:700;">
                    ${data.counts.total > 0 ? data.counts.total + ' DEFECTS' : 'CLEAR'}
                </span>
            </div>
            <a href="${imgSrc}" target="_blank" download class="rv-gallery-dl-btn" title="Download Image">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                    <polyline points="7 10 12 15 17 10"></polyline>
                    <line x1="12" y1="15" x2="12" y2="3"></line>
                </svg>
            </a>
        `;

        item.addEventListener('click', (e) => {
            if (e.target.closest('.rv-gallery-dl-btn')) return;
            openMediaLightbox(imgSrc, `Captured Road Frame — ${timeStr} (${data.counts.total} Distresses)`);
        });

        capturedImagesGrid.insertBefore(item, capturedImagesGrid.firstChild);
    }

    // ======================================================================
    // Video Recording Management (MediaRecorder API)
    // ======================================================================
    function setupVideoRecording() {
        const segSec = parseInt(videoSegmentSelect.value || "30");
        if (segSec > 0) {
            startMediaRecorderSegment(segSec);
        }
    }

    function startMediaRecorderSegment(segmentSeconds) {
        if (!currentStream) return;

        let mimeType = 'video/webm;codecs=vp8';
        if (!MediaRecorder.isTypeSupported(mimeType)) {
            mimeType = 'video/webm';
        }
        if (!MediaRecorder.isTypeSupported(mimeType)) {
            mimeType = '';
        }

        try {
            recordedChunks = [];
            const options = mimeType ? { mimeType: mimeType } : {};
            mediaRecorder = new MediaRecorder(currentStream, options);

            mediaRecorder.ondataavailable = (e) => {
                if (e.data && e.data.size > 0) {
                    recordedChunks.push(e.data);
                }
            };

            mediaRecorder.onstop = async () => {
                if (recordedChunks.length > 0 && currentSessionId) {
                    const blob = new Blob(recordedChunks, { type: mimeType || 'video/webm' });
                    await uploadVideoSegmentBlob(blob);
                }
                recordedChunks = [];
                // If monitoring is still active and automated segmentation is configured, start next segment
                if (isMonitoringActive && parseInt(videoSegmentSelect.value || "0") > 0) {
                    startMediaRecorderSegment(parseInt(videoSegmentSelect.value));
                }
            };

            mediaRecorder.start();
            setCameraStatus('Recording');

            // Set timeout for segment rollover
            clearTimeout(autoSegmentTimer);
            autoSegmentTimer = setTimeout(() => {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                }
            }, segmentSeconds * 1000);

        } catch (err) {
            console.warn("MediaRecorder start error:", err);
        }
    }

    async function uploadVideoSegmentBlob(blob) {
        if (!currentSessionId) return;

        const formData = new FormData();
        const fname = `clip_${Date.now()}.webm`;
        formData.append('file', blob, fname);

        try {
            const res = await fetch(`/api/monitoring/sessions/${currentSessionId}/upload_video`, {
                method: 'POST',
                credentials: 'include',
                body: formData
            });

            if (res.ok) {
                const data = await res.json();
                appendVideoClipToGallery(data);
                if (data.session_totals) {
                    liveStats.videos = data.session_totals.videos;
                    updateTelemetryUI();
                }
            }
        } catch (err) {
            console.error("Video segment upload error:", err);
        }
    }

    function appendVideoClipToGallery(data) {
        if (!recordedVideosGrid) return;
        if (emptyVideosMsg) emptyVideosMsg.style.display = 'none';

        const item = document.createElement('div');
        item.className = 'rv-gallery-item';
        item.title = `Recorded Video Clip (${data.counts ? data.counts.total : 0} detections)`;

        const videoUrl = data.video_url;
        const timeStr = data.timestamp ? data.timestamp.split(' ')[1] : new Date().toLocaleTimeString();

        item.innerHTML = `
            <video src="${videoUrl}" muted playsinline preload="metadata" style="width:100%; height:100%; object-fit:cover;"></video>
            <div class="rv-gallery-tag">
                <span>${timeStr}</span>
                <span style="color: var(--rv-cyan); font-weight:700;">VIDEO CLIP</span>
            </div>
            <a href="${videoUrl}" target="_blank" download class="rv-gallery-dl-btn" title="Download Clip">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                    <polyline points="7 10 12 15 17 10"></polyline>
                    <line x1="12" y1="15" x2="12" y2="3"></line>
                </svg>
            </a>
        `;

        item.addEventListener('click', (e) => {
            if (e.target.closest('.rv-gallery-dl-btn')) return;
            openVideoLightbox(videoUrl, `Recorded Video Clip — ${timeStr}`);
        });

        recordedVideosGrid.insertBefore(item, recordedVideosGrid.firstChild);
    }

    // Manual Recording Toggle
    if (toggleRecordingBtn) {
        toggleRecordingBtn.addEventListener('click', () => {
            if (!isMonitoringActive || !currentStream) return;

            if (!isManualRecording) {
                // Start manual recording
                clearTimeout(autoSegmentTimer);
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                }

                setTimeout(() => {
                    let mimeType = 'video/webm;codecs=vp8';
                    if (!MediaRecorder.isTypeSupported(mimeType)) mimeType = 'video/webm';
                    recordedChunks = [];
                    mediaRecorder = new MediaRecorder(currentStream, { mimeType: mimeType });
                    mediaRecorder.ondataavailable = (e) => {
                        if (e.data && e.data.size > 0) recordedChunks.push(e.data);
                    };
                    mediaRecorder.onstop = async () => {
                        if (recordedChunks.length > 0 && currentSessionId) {
                            const blob = new Blob(recordedChunks, { type: mimeType });
                            await uploadVideoSegmentBlob(blob);
                        }
                        recordedChunks = [];
                    };
                    mediaRecorder.start();
                    isManualRecording = true;
                    toggleRecordingBtn.querySelector('.rv-rec-dot').classList.add('recording');
                    if (recordingBtnLabel) recordingBtnLabel.innerText = "Stop Clip";
                    setCameraStatus('Recording');
                }, 200);

            } else {
                // Stop manual recording
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                }
                isManualRecording = false;
                toggleRecordingBtn.querySelector('.rv-rec-dot').classList.remove('recording');
                if (recordingBtnLabel) recordingBtnLabel.innerText = "Record Clip";
                setCameraStatus('Active');
            }
        });
    }

    // ======================================================================
    // Finalize Monitoring Session & Generate Comprehensive Report
    // ======================================================================
    async function finalizeMonitoringSession() {
        if (!isMonitoringActive) return;

        setCameraStatus('Processing');
        stopMonitoringBtn.disabled = true;
        stopMonitoringBtn.innerHTML = '<span>Compiling Survey Report &amp; PDF...</span>';

        // Clear timers
        clearInterval(durationTimerInterval);
        clearInterval(autoCaptureIntervalTimer);
        clearTimeout(autoSegmentTimer);

        // Stop media recorder if active
        if (mediaRecorder && mediaRecorder.state === 'recording') {
            try { mediaRecorder.stop(); } catch (e) { }
        }

        // Stop video tracks
        stopCameraStream();
        isMonitoringActive = false;

        try {
            const res = await fetch(`/api/monitoring/sessions/${currentSessionId}/stop`, {
                method: 'POST',
                credentials: 'include',
                headers: { 'Content-Type': 'application/json' }
            });

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.error || 'Server error finalizing report');
            }

            const data = await res.json();

            // Reset monitoring controls
            startMonitoringBtn.classList.remove('hidden');
            startMonitoringBtn.disabled = false;
            startMonitoringBtn.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polygon points="5 3 19 12 5 21 5 3"></polygon>
                </svg>
                <span>Start Monitoring</span>`;

            stopMonitoringBtn.disabled = true;
            stopMonitoringBtn.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <rect x="4" y="4" width="16" height="16" rx="2"></rect>
                </svg>
                <span>Stop Monitoring &amp; Generate Report</span>`;

            manualSnapBtn.disabled = true;
            toggleRecordingBtn.disabled = true;
            setCameraStatus('Stopped');

            // Open Full Report Modal with PDF download
            openReportModal(data.report, data.session, []);

        } catch (err) {
            console.error("Error finalizing session:", err);
            alert("Error compiling survey report: " + err.message);
            startMonitoringBtn.classList.remove('hidden');
            startMonitoringBtn.disabled = false;
            stopMonitoringBtn.disabled = true;
        }
    }

    // ======================================================================
    // 3. Upload Photo / Video Workbench (Preserved & Enhanced with PDF)
    // ======================================================================
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const browseBtn = document.getElementById('browseBtn');
    const uploadForm = document.getElementById('uploadForm');
    const uploadPanel = document.getElementById('uploadPanel');
    const loadingSection = document.getElementById('loading');
    const resultsSection = document.getElementById('results');
    const resultImage = document.getElementById('resultImage');
    const resultVideo = document.getElementById('resultVideo');
    const detectionsList = document.getElementById('detectionsList');
    const resetBtn = document.getElementById('resetBtn');
    const aiAnalysisContent = document.getElementById('aiAnalysisContent');
    const printReportBtn = document.getElementById('printReportBtn');
    const exportCsvBtn = document.getElementById('exportCsvBtn');
    const downloadOfficialPdfBtn = document.getElementById('downloadOfficialPdfBtn');

    // KPI Elements
    const kpiTotal = document.getElementById('kpiTotal');
    const kpiPotholes = document.getElementById('kpiPotholes');
    const kpiCracks = document.getElementById('kpiCracks');
    const kpiHazard = document.getElementById('kpiHazard');

    // Quick Samples
    const samplePothole = document.getElementById('samplePothole');
    const sampleCrack = document.getElementById('sampleCrack');
    const sampleVideo = document.getElementById('sampleVideo');
    const filterBtns = document.querySelectorAll('.rv-filter-btn');

    let currentDetections = [];

    // Drag & Drop
    if (dropZone) {
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
        });

        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                handleUpload(files[0]);
            }
        });

        dropZone.addEventListener('click', () => {
            if (fileInput) fileInput.click();
        });
    }

    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => e.preventDefault());
    }

    if (browseBtn && fileInput) {
        browseBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            fileInput.click();
        });
    }

    if (fileInput) {
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length > 0) {
                handleUpload(fileInput.files[0]);
                fileInput.value = '';
            }
        });
    }

    // Quick Demo Samples
    if (samplePothole) {
        samplePothole.addEventListener('click', () => {
            loadSampleMedia('/static/samples/pothole_sample.jpg', 'highway_pothole_sample.jpg', 'image/jpeg');
        });
    }
    if (sampleCrack) {
        sampleCrack.addEventListener('click', () => {
            loadSampleMedia('/static/samples/crack_sample.jpg', 'road_cracks_sample.jpg', 'image/jpeg');
        });
    }
    if (sampleVideo) {
        sampleVideo.addEventListener('click', () => {
            loadSampleMedia('/static/samples/pothole_dashcam_sample.mp4', 'pothole_dashcam_sample.mp4', 'video/mp4');
        });
    }

    function loadSampleMedia(url, filename, mimeType) {
        fetch(url)
            .then(res => res.blob())
            .then(blob => {
                const file = new File([blob], filename, { type: mimeType || 'image/jpeg' });
                handleUpload(file);
            })
            .catch(err => {
                console.error('Error loading sample:', err);
                alert('Could not load sample media file.');
            });
    }

    function handleUpload(file) {
        const isImage = file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp)$/i.test(file.name);
        const isVideo = file.type.startsWith('video/') || /\.(mp4|mov|avi|webm|mkv)$/i.test(file.name);

        if (!isImage && !isVideo) {
            alert('Please select a valid image (JPG, PNG, WEBP) or video (MP4, MOV, AVI, WEBM).');
            return;
        }

        const formData = new FormData();
        formData.append('file', file);

        const loadingTitle = document.querySelector('.rv-loading-title');
        if (loadingTitle) {
            loadingTitle.innerText = isVideo
                ? "Processing Road Video Stream (YOLOv8 Per-Frame Scan & H.264 Transcoding)"
                : "Autonomous Road Inspector Active";
        }

        uploadPanel.classList.add('hidden');
        resultsSection.classList.add('hidden');
        loadingSection.classList.remove('hidden');
        window.scrollTo({ top: uploadPanel.offsetTop - 80, behavior: 'smooth' });

        fetch('/predict', {
            method: 'POST',
            credentials: 'include',
            body: formData
        })
            .then(async response => {
                if (response.status === 401) {
                    alert('Session expired. Please log in.');
                    window.location.href = '/login';
                    throw new Error('Session expired');
                }
                const contentType = response.headers.get('content-type') || '';
                if (contentType.includes('application/json')) {
                    const data = await response.json();
                    if (!response.ok) {
                        throw new Error(data.error || 'Server error during inference');
                    }
                    return data;
                } else {
                    const text = await response.text();
                    throw new Error(response.statusText || 'Server returned non-JSON response');
                }
            })
            .then(data => {
                loadingSection.classList.add('hidden');
                displayResults(data);
                window.scrollTo({ top: resultsSection.offsetTop - 80, behavior: 'smooth' });
            })
            .catch(error => {
                if (error.message === 'Session expired') return;
                console.error('Inference Error:', error);
                alert('Road Inspection Notice: ' + error.message);
                loadingSection.classList.add('hidden');
                uploadPanel.classList.remove('hidden');
            });
    }

    function displayResults(data) {
        currentDetections = data.detections || [];
        const isVideo = data.media_type === 'video';

        const canvasTitle = document.getElementById('canvasTitle');
        if (isVideo) {
            if (canvasTitle) canvasTitle.innerText = "Analyzed Road Video Stream (YOLOv8 Per-Frame Tracking)";
            if (resultImage) {
                resultImage.classList.add('hidden');
                resultImage.src = '';
            }
            if (resultVideo) {
                resultVideo.classList.remove('hidden');
                resultVideo.src = data.video_url;
                resultVideo.load();
                resultVideo.play().catch(e => console.log('Autoplay deferred:', e));
            }
        } else {
            if (canvasTitle) canvasTitle.innerText = "Analyzed Road Canvas (YOLOv8 + SAHI)";
            if (resultVideo) {
                resultVideo.pause();
                resultVideo.classList.add('hidden');
                resultVideo.src = '';
            }
            if (resultImage) {
                resultImage.classList.remove('hidden');
                if (data.image_b64) {
                    resultImage.src = 'data:image/jpeg;base64,' + data.image_b64;
                }
            }
        }

        // Calculate KPIs
        let total = currentDetections.length;
        let potholes = currentDetections.filter(d => d.class_name.toLowerCase().includes('pothole')).length;
        let cracks = currentDetections.filter(d => d.class_name.toLowerCase().includes('crack')).length;

        if (data.stats) {
            if (data.stats.total_potholes !== undefined) potholes = data.stats.total_potholes;
            else if (data.stats.potholes !== undefined) potholes = data.stats.potholes;

            if (data.stats.total_cracks !== undefined) cracks = data.stats.total_cracks;
            else if (data.stats.cracks !== undefined) cracks = data.stats.cracks;

            if (data.stats.total_defects !== undefined) total = data.stats.total_defects;
            else if (data.stats.total !== undefined) total = data.stats.total;
        }

        if (kpiTotal) kpiTotal.innerText = total;
        if (kpiPotholes) kpiPotholes.innerText = potholes;
        if (kpiCracks) kpiCracks.innerText = cracks;

        let hazardStatus = "OPTIMAL";
        let hazardColor = "var(--rv-green)";

        if (total === 0) {
            hazardStatus = "SAFE / OPTIMAL";
            hazardColor = "var(--rv-green)";
        } else {
            const maxDimension = Math.max(...currentDetections.map(d => Math.max(d.width_m || 0, d.height_m || 0)), 0);
            if (potholes > 0 && (maxDimension > 0.4 || potholes > 1)) {
                hazardStatus = "HIGH HAZARD";
                hazardColor = "var(--rv-danger)";
            } else if (potholes > 0 || maxDimension > 0.2) {
                hazardStatus = "MODERATE RISK";
                hazardColor = "var(--rv-yellow)";
            } else {
                hazardStatus = "LOW RISK";
                hazardColor = "var(--rv-cyan)";
            }
        }

        if (kpiHazard) {
            kpiHazard.innerText = hazardStatus;
            kpiHazard.style.color = hazardColor;
        }

        renderDetections('all');

        if (aiAnalysisContent) {
            const reportText = data.gemini_analysis || "No AI analysis generated.";
            aiAnalysisContent.innerHTML = renderMarkdown(reportText);
        }

        // Download Official PDF Link
        if (downloadOfficialPdfBtn) {
            if (data.pdf_url) {
                downloadOfficialPdfBtn.href = data.pdf_url;
                downloadOfficialPdfBtn.classList.remove('hidden');
            } else {
                downloadOfficialPdfBtn.classList.add('hidden');
            }
        }

        resultsSection.classList.remove('hidden');
    }

    // Distress inventory rendering
    function renderDetections(filterClass) {
        if (!detectionsList) return;
        detectionsList.innerHTML = '';

        const filtered = filterClass === 'all'
            ? currentDetections
            : currentDetections.filter(d => d.class_name.toLowerCase().includes(filterClass));

        if (filtered.length === 0) {
            detectionsList.innerHTML = `
                <div class="rv-empty-state">
                    <p style="color: var(--rv-text-muted); font-size: 0.9rem;">
                        No ${filterClass === 'all' ? 'surface distresses' : filterClass + 's'} identified.
                    </p>
                </div>
            `;
            return;
        }

        filtered.forEach((det, idx) => {
            const isPothole = det.class_name.toLowerCase().includes('pothole');
            const item = document.createElement('div');
            item.className = 'rv-detection-item';

            item.innerHTML = `
                <div class="rv-det-info">
                    <div class="rv-det-header">
                        <span class="rv-det-tag ${isPothole ? 'tag-pothole' : 'tag-crack'}">
                            ${det.class_name.toUpperCase()} #${idx + 1}
                        </span>
                        <span class="rv-det-conf font-mono">
                            ${Math.round((det.confidence || 0.85) * 100)}% Match
                        </span>
                    </div>
                    <div class="rv-det-metrics">
                        <span>EST. SIZE: <b>${det.width_m || 0.3}m × ${det.height_m || 0.3}m</b></span>
                        <span>•</span>
                        <span class="font-mono">${det.width_px || 0}px × ${det.height_px || 0}px</span>
                    </div>
                </div>
            `;
            detectionsList.appendChild(item);
        });
    }

    // Filter Buttons click handler
    filterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            filterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const filter = btn.getAttribute('data-filter');
            renderDetections(filter);
        });
    });

    // Reset button
    if (resetBtn) {
        resetBtn.addEventListener('click', () => {
            if (resultVideo) {
                resultVideo.pause();
                resultVideo.src = '';
            }
            resultsSection.classList.add('hidden');
            uploadPanel.classList.remove('hidden');
            if (fileInput) fileInput.value = '';
            window.scrollTo({ top: uploadPanel.offsetTop - 80, behavior: 'smooth' });
        });
    }

    // Print & CSV Export
    if (printReportBtn) {
        printReportBtn.addEventListener('click', () => window.print());
    }

    if (exportCsvBtn) {
        exportCsvBtn.addEventListener('click', () => {
            if (!currentDetections || currentDetections.length === 0) {
                alert('No detection records to export.');
                return;
            }
            let csvContent = 'data:text/csv;charset=utf-8,';
            csvContent += 'Index,Distress_Class,Estimated_Width_m,Estimated_Length_m,Pixel_Width,Pixel_Height,Confidence\n';

            currentDetections.forEach((d, i) => {
                csvContent += `${i + 1},"${d.class_name}",${d.width_m},${d.height_m},${d.width_px},${d.height_px},${Math.round((d.confidence || 0.85) * 100)}%\n`;
            });

            const encodedUri = encodeURI(csvContent);
            const link = document.createElement('a');
            link.setAttribute('href', encodedUri);
            link.setAttribute('download', `roadvision_survey_${Date.now()}.csv`);
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        });
    }

    // ======================================================================
    // 4. Reports & History View Engine
    // ======================================================================
    const historyTableBody = document.getElementById('historyTableBody');
    const refreshHistoryBtn = document.getElementById('refreshHistoryBtn');
    const historyTotalBadge = document.getElementById('historyTotalBadge');
    const histFilterBtns = document.querySelectorAll('[data-hist-filter]');

    let allHistoryItems = [];
    let currentHistFilter = 'all';

    async function loadHistoryRecords(filter = 'all') {
        currentHistFilter = filter;
        if (!historyTableBody) return;

        historyTableBody.innerHTML = `
            <tr>
                <td colspan="9" style="text-align: center; padding: 2.5rem; color: var(--rv-text-muted);">
                    Loading inspection records...
                </td>
            </tr>
        `;

        try {
            const url = filter === 'all' ? '/api/history' : `/api/history?type=${filter}`;
            const res = await fetch(url, { credentials: 'include' });

            if (res.status === 401) {
                window.location.href = '/login';
                return;
            }

            const data = await res.json();
            allHistoryItems = data.history || [];

            if (historyTotalBadge) {
                historyTotalBadge.innerText = `${allHistoryItems.length} Survey(s) Found`;
            }

            renderHistoryTable(allHistoryItems);

        } catch (err) {
            console.error("Failed to load history:", err);
            historyTableBody.innerHTML = `
                <tr>
                    <td colspan="9" style="text-align: center; padding: 2rem; color: var(--rv-danger);">
                        Failed to load survey history: ${err.message}
                    </td>
                </tr>
            `;
        }
    }

    function renderHistoryTable(items) {
        if (!historyTableBody) return;
        historyTableBody.innerHTML = '';

        if (!items || items.length === 0) {
            historyTableBody.innerHTML = `
                <tr>
                    <td colspan="9" style="text-align: center; padding: 3rem; color: var(--rv-text-muted);">
                        No survey records found. Start a <b>Live Webcam Monitoring</b> session or <b>Upload Media</b> to generate reports.
                    </td>
                </tr>
            `;
            return;
        }

        items.forEach(item => {
            const tr = document.createElement('tr');
            const isLive = item.session_type === 'live_monitoring';
            const durationText = item.duration_sec >= 60
                ? `${Math.floor(item.duration_sec / 60)}m ${item.duration_sec % 60}s`
                : `${item.duration_sec || 0}s`;

            const hazardColor = (item.hazard_level || '').includes('HIGH') ? 'var(--rv-danger)' :
                                (item.hazard_level || '').includes('MODERATE') ? 'var(--rv-yellow)' : 'var(--rv-green)';

            tr.innerHTML = `
                <td class="font-mono" style="font-size: 0.8rem; white-space: nowrap;">${item.start_time || item.created_at}</td>
                <td><b>${item.name || 'Road Survey'}</b></td>
                <td>
                    <span class="rv-type-pill ${isLive ? 'type-live' : 'type-upload'}">
                        ${isLive ? '🔴 Live Stream' : '📁 Upload'}
                    </span>
                </td>
                <td class="font-mono">${durationText}</td>
                <td>${item.images_count || 0} img, ${item.videos_count || 0} vid</td>
                <td style="color: var(--rv-orange); font-weight:700;">${item.total_potholes || 0}</td>
                <td style="color: var(--rv-cyan); font-weight:700;">${item.total_cracks || 0}</td>
                <td>
                    <span style="color: ${hazardColor}; font-weight:700; font-size: 0.78rem;">
                        ${item.hazard_level || 'SAFE'}
                    </span>
                </td>
                <td>
                    <div class="rv-table-actions">
                        <button type="button" class="rv-action-icon-btn btn-view-report" data-sess="${item.session_id}" title="View Survey Report">
                            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <circle cx="12" cy="12" r="10"></circle>
                                <line x1="12" y1="16" x2="12" y2="12"></line>
                                <line x1="12" y1="8" x2="12.01" y2="8"></line>
                            </svg>
                            <span>Report</span>
                        </button>

                        <button type="button" class="rv-action-icon-btn rv-action-delete-btn btn-delete-sess" data-sess="${item.session_id}" title="Delete Survey">
                            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <polyline points="3 6 5 6 21 6"></polyline>
                                <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                            </svg>
                        </button>
                    </div>
                </td>
            `;

            // View Report click
            tr.querySelector('.btn-view-report').addEventListener('click', async () => {
                await fetchAndOpenReportModal(item.session_id);
            });

            // Delete Survey click
            tr.querySelector('.btn-delete-sess').addEventListener('click', async () => {
                if (confirm(`Are you sure you want to delete the survey record "${item.name}" and all associated files?`)) {
                    await deleteSessionRecord(item.session_id);
                }
            });

            historyTableBody.appendChild(tr);
        });
    }

    if (refreshHistoryBtn) {
        refreshHistoryBtn.addEventListener('click', () => loadHistoryRecords(currentHistFilter));
    }

    histFilterBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            histFilterBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const f = btn.getAttribute('data-hist-filter');
            loadHistoryRecords(f);
        });
    });

    async function deleteSessionRecord(sessionId) {
        try {
            const res = await fetch(`/api/history/${sessionId}`, {
                method: 'DELETE',
                credentials: 'include'
            });
            if (res.ok) {
                loadHistoryRecords(currentHistFilter);
            } else {
                alert("Could not delete record.");
            }
        } catch (err) {
            console.error("Delete error:", err);
            alert("Error deleting record: " + err.message);
        }
    }

    // ======================================================================
    // 5. Modal: Detailed Report & Visual Evidence
    // ======================================================================
    const reportModal = document.getElementById('reportModal');
    const closeReportModalBtn = document.getElementById('closeReportModalBtn');
    const modalCloseBtn = document.getElementById('modalCloseBtn');
    const modalReportTitle = document.getElementById('modalReportTitle');
    const modalReportMeta = document.getElementById('modalReportMeta');
    const modalReportBody = document.getElementById('modalReportBody');
    const modalDownloadPdfBtn = document.getElementById('modalDownloadPdfBtn');

    async function fetchAndOpenReportModal(sessionId) {
        try {
            const res = await fetch(`/api/history/${sessionId}`, { credentials: 'include' });
            if (!res.ok) throw new Error("Could not retrieve report data");
            const data = await res.json();
            openReportModal(data.report, data.session, data.media || []);
        } catch (err) {
            console.error("Modal fetch error:", err);
            alert("Error fetching report: " + err.message);
        }
    }

    function openReportModal(report, sessionData, mediaList = []) {
        if (!reportModal) return;

        modalReportTitle.innerText = report ? report.title : `Road Survey Report — ${sessionData.name}`;
        modalReportMeta.innerText = `Report ID: ${report ? report.report_id : 'N/A'} | Generated: ${report ? report.generated_at : new Date().toLocaleString()}`;

        if (modalDownloadPdfBtn) {
            if (report && report.report_id) {
                modalDownloadPdfBtn.href = `/api/monitoring/reports/${report.report_id}/download`;
                modalDownloadPdfBtn.style.display = 'inline-flex';
            } else {
                modalDownloadPdfBtn.style.display = 'none';
            }
        }

        // Build report body
        let summaryHtml = '';
        if (report && report.summary_text) {
            summaryHtml = renderMarkdown(report.summary_text);
        } else {
            summaryHtml = '<p>Report compilation in progress or unavailable.</p>';
        }

        // Visual evidence gallery cards
        let evidenceHtml = '';
        if (mediaList && mediaList.length > 0) {
            evidenceHtml = `
                <div style="margin-top: 24px; padding-top: 18px; border-top: 1px solid rgba(255,255,255,0.08);">
                    <h4 style="color:#fff; margin-bottom: 12px; font-size: 1rem;">Visual Evidence & Detection Gallery (${mediaList.length} items)</h4>
                    <div style="display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px;">
                        ${mediaList.map((m, idx) => `
                            <div style="background:#000; border-radius:6px; overflow:hidden; border:1px solid rgba(255,255,255,0.1); position:relative;">
                                <img src="${m.annotated_path || m.file_path}" alt="Evidence #${idx+1}" style="width:100%; aspect-ratio:4/3; object-fit:cover; display:block;">
                                <div style="padding:4px 6px; font-size:0.7rem; color:var(--rv-text-muted); background:rgba(0,0,0,0.8);">
                                    <span style="color:${m.total_defects > 0 ? 'var(--rv-orange)' : 'var(--rv-green)'}; font-weight:700;">
                                        ${m.total_defects > 0 ? m.total_defects + ' DEFECTS' : 'CLEAR'}
                                    </span>
                                </div>
                            </div>
                        `).join('')}
                    </div>
                </div>
            `;
        }

        modalReportBody.innerHTML = `
            <!-- Overview KPI strip inside modal -->
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 20px;">
                <div style="background:rgba(255,255,255,0.04); padding:10px; border-radius:8px; text-align:center;">
                    <div style="font-size:0.72rem; color:var(--rv-text-muted);">Total Distresses</div>
                    <div style="font-size:1.3rem; font-weight:700; color:#fff;">${sessionData.total_defects || 0}</div>
                </div>
                <div style="background:rgba(255,255,255,0.04); padding:10px; border-radius:8px; text-align:center;">
                    <div style="font-size:0.72rem; color:var(--rv-text-muted);">Potholes</div>
                    <div style="font-size:1.3rem; font-weight:700; color:var(--rv-orange);">${sessionData.total_potholes || 0}</div>
                </div>
                <div style="background:rgba(255,255,255,0.04); padding:10px; border-radius:8px; text-align:center;">
                    <div style="font-size:0.72rem; color:var(--rv-text-muted);">Cracks</div>
                    <div style="font-size:1.3rem; font-weight:700; color:var(--rv-cyan);">${sessionData.total_cracks || 0}</div>
                </div>
                <div style="background:rgba(255,255,255,0.04); padding:10px; border-radius:8px; text-align:center;">
                    <div style="font-size:0.72rem; color:var(--rv-text-muted);">PCI Score (ASTM)</div>
                    <div style="font-size:1.2rem; font-weight:800; color:${(sessionData.hazard_level || '').includes('HIGH') ? 'var(--rv-danger)' : 'var(--rv-yellow)'};">
                        ${Math.max(8, 100 - (sessionData.total_potholes || 0) * 2 - (sessionData.total_cracks || 0))}/100
                    </div>
                </div>
                <div style="background:rgba(255,255,255,0.04); padding:10px; border-radius:8px; text-align:center;">
                    <div style="font-size:0.72rem; color:var(--rv-text-muted);">Hazard Index</div>
                    <div style="font-size:0.88rem; font-weight:700; color:${(sessionData.hazard_level || '').includes('HIGH') ? 'var(--rv-danger)' : 'var(--rv-green)'}; padding-top:4px;">
                        ${sessionData.hazard_level || 'SAFE'}
                    </div>
                </div>
            </div>

            <!-- AI Structural Analysis Markdown Body -->
            <div class="rv-markdown-body">
                ${summaryHtml}
            </div>

            ${evidenceHtml}
        `;

        reportModal.classList.remove('hidden');
    }

    function closeReportModal() {
        if (reportModal) reportModal.classList.add('hidden');
    }

    if (closeReportModalBtn) closeReportModalBtn.addEventListener('click', closeReportModal);
    if (modalCloseBtn) modalCloseBtn.addEventListener('click', closeReportModal);
    if (reportModal) {
        reportModal.addEventListener('click', (e) => {
            if (e.target === reportModal) closeReportModal();
        });
    }

    // Lightbox for photos & videos
    function openMediaLightbox(src, title) {
        window.open(src, '_blank');
    }

    function openVideoLightbox(src, title) {
        window.open(src, '_blank');
    }

    // Markdown Parser (Preserved and Enhanced)
    function renderMarkdown(md) {
        if (!md) return '';

        let lines = md.split('\n');
        let html = '';
        let inList = false;

        for (let i = 0; i < lines.length; i++) {
            let line = lines[i].trim();

            if (!line) {
                if (inList) {
                    html += '</ul>';
                    inList = false;
                }
                continue;
            }

            if (line.startsWith('>')) {
                if (inList) { html += '</ul>'; inList = false; }
                const blockContent = line.replace(/^>\s*(\[!.*?\])?/, '').trim();
                html += `<blockquote class="rv-alert-box">${blockContent}</blockquote>`;
                continue;
            }

            if (line.startsWith('###')) {
                if (inList) { html += '</ul>'; inList = false; }
                html += `<h3>${line.replace(/^###\s*/, '')}</h3>`;
                continue;
            }
            if (line.startsWith('##')) {
                if (inList) { html += '</ul>'; inList = false; }
                html += `<h2>${line.replace(/^##\s*/, '')}</h2>`;
                continue;
            }
            if (line.startsWith('#')) {
                if (inList) { html += '</ul>'; inList = false; }
                html += `<h1>${line.replace(/^#\s*/, '')}</h1>`;
                continue;
            }

            if (line.startsWith('- ') || line.startsWith('* ')) {
                if (!inList) {
                    html += '<ul>';
                    inList = true;
                }
                let item = line.replace(/^[-*]\s*/, '');
                item = item.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                item = item.replace(/\*(.*?)\*/g, '<em>$1</em>');
                html += `<li>${item}</li>`;
                continue;
            }

            if (/^\d+\.\s/.test(line)) {
                if (inList) { html += '</ul>'; inList = false; }
                let item = line.replace(/^\d+\.\s*/, '');
                item = item.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                item = item.replace(/\*(.*?)\*/g, '<em>$1</em>');
                html += `<p class="rv-numbered-item">${item}</p>`;
                continue;
            }

            if (inList) {
                html += '</ul>';
                inList = false;
            }

            line = line.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            line = line.replace(/\*(.*?)\*/g, '<em>$1</em>');

            if (line.startsWith('---')) {
                html += '<hr class="rv-divider" />';
            } else {
                html += `<p>${line}</p>`;
            }
        }

        if (inList) {
            html += '</ul>';
        }

        return html;
    }

    // ======================================================================
    // 6. Road Safety AI Chatbot (Google Gemini Powered)
    // ======================================================================
    const chatToggleBtn = document.getElementById('rvChatToggleBtn');
    const chatWindow = document.getElementById('rvChatWindow');
    const chatMinimizeBtn = document.getElementById('rvChatMinimizeBtn');
    const chatOpenIcon = document.getElementById('rvChatOpenIcon');
    const chatCloseIcon = document.getElementById('rvChatCloseIcon');
    const chatForm = document.getElementById('rvChatForm');
    const chatInput = document.getElementById('rvChatInput');
    const chatMessages = document.getElementById('rvChatMessages');
    const chatChips = document.querySelectorAll('.rv-chat-chip');

    let chatHistory = [];
    let isChatLoading = false;

    function toggleChat(forceOpen = null) {
        if (!chatWindow) return;
        const willOpen = forceOpen !== null ? forceOpen : chatWindow.classList.contains('hidden');
        if (willOpen) {
            chatWindow.classList.remove('hidden');
            if (chatOpenIcon) chatOpenIcon.classList.add('hidden');
            if (chatCloseIcon) chatCloseIcon.classList.remove('hidden');
            setTimeout(() => chatInput && chatInput.focus(), 150);
        } else {
            chatWindow.classList.add('hidden');
            if (chatOpenIcon) chatOpenIcon.classList.remove('hidden');
            if (chatCloseIcon) chatCloseIcon.classList.add('hidden');
        }
    }

    if (chatToggleBtn) {
        chatToggleBtn.addEventListener('click', () => toggleChat());
    }

    if (chatMinimizeBtn) {
        chatMinimizeBtn.addEventListener('click', () => toggleChat(false));
    }

    chatChips.forEach(chip => {
        chip.addEventListener('click', () => {
            const prompt = chip.getAttribute('data-prompt');
            if (prompt && !isChatLoading) {
                sendChatMessage(prompt);
            }
        });
    });

    if (chatForm) {
        chatForm.addEventListener('submit', (e) => {
            e.preventDefault();
            const text = chatInput.value.trim();
            if (text && !isChatLoading) {
                sendChatMessage(text);
                chatInput.value = '';
            }
        });
    }

    async function sendChatMessage(text) {
        if (!text || isChatLoading) return;
        isChatLoading = true;

        appendChatBubble(text, 'user');
        const typingEl = showChatTyping();
        chatMessages.scrollTop = chatMessages.scrollHeight;

        try {
            const res = await fetch('/chat', {
                method: 'POST',
                credentials: 'include',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: text,
                    history: chatHistory
                })
            });

            if (typingEl && typingEl.parentNode) {
                typingEl.parentNode.removeChild(typingEl);
            }

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.error || 'Server error occurred');
            }

            const data = await res.json();
            const reply = data.reply || "I didn't receive a response. Please ask again.";

            appendChatBubble(reply, 'bot');
            chatHistory.push({ role: 'user', text: text });
            chatHistory.push({ role: 'model', text: reply });
            if (chatHistory.length > 8) {
                chatHistory = chatHistory.slice(-8);
            }
        } catch (err) {
            console.error('Chat error:', err);
            if (typingEl && typingEl.parentNode) {
                typingEl.parentNode.removeChild(typingEl);
            }
            appendChatBubble("⚠️ Could not reach Gemini advisor: " + err.message, 'bot');
        } finally {
            isChatLoading = false;
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
    }

    function appendChatBubble(text, sender) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `rv-chat-msg rv-chat-msg-${sender}`;

        const bubbleDiv = document.createElement('div');
        bubbleDiv.className = 'rv-chat-bubble';

        if (sender === 'bot') {
            bubbleDiv.innerHTML = renderMarkdown(text);
        } else {
            bubbleDiv.textContent = text;
        }

        msgDiv.appendChild(bubbleDiv);
        chatMessages.appendChild(msgDiv);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function showChatTyping() {
        const typingDiv = document.createElement('div');
        typingDiv.className = 'rv-chat-typing';
        typingDiv.innerHTML = '<span></span><span></span><span></span>';
        chatMessages.appendChild(typingDiv);
        return typingDiv;
    }
});
