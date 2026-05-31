/* ============================================
   Multilingual Voice Assistant - App Logic
   Handles recording, upload, API calls, UI
   ============================================ */

// --- State ---
let currentMode = 'preserve';
let audioBlob = null;
let audioFileName = '';
let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;
let recordingInterval = null;
let recordingSeconds = 0;

// --- Initialization ---
document.addEventListener('DOMContentLoaded', () => {
    // Load saved API key
    const savedKey = localStorage.getItem('gemini_api_key');
    if (savedKey) {
        document.getElementById('geminiKey').value = savedKey;
    }

    // Save API key on change
    document.getElementById('geminiKey').addEventListener('input', (e) => {
        localStorage.setItem('gemini_api_key', e.target.value);
    });

    // Drag and drop
    const uploadArea = document.getElementById('uploadArea');
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });
});


// --- Settings ---
function toggleSettings() {
    document.getElementById('settingsPanel').classList.toggle('open');
}

function toggleKeyVisibility() {
    const input = document.getElementById('geminiKey');
    input.type = input.type === 'password' ? 'text' : 'password';
}


// --- Mode Selection ---
function selectMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.mode-card').forEach(card => {
        card.classList.toggle('active', card.dataset.mode === mode);
    });
}


// --- Recording ---
async function toggleRecording() {
    if (isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
}

async function startRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                sampleRate: 16000,
                echoCancellation: true,
                noiseSuppression: true,
            }
        });

        // Try wav/webm formats
        const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
            ? 'audio/webm;codecs=opus'
            : 'audio/webm';

        mediaRecorder = new MediaRecorder(stream, { mimeType });
        audioChunks = [];

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = () => {
            const blob = new Blob(audioChunks, { type: mimeType });
            setAudioBlob(blob, `recording_${Date.now()}.webm`);
            stream.getTracks().forEach(track => track.stop());
        };

        mediaRecorder.start(100); // Collect data every 100ms
        isRecording = true;
        recordingSeconds = 0;

        // Update UI
        const btn = document.getElementById('recordBtn');
        btn.classList.add('recording');
        document.getElementById('micIcon').classList.add('hidden');
        document.getElementById('stopIcon').classList.remove('hidden');
        document.getElementById('recordLabel').textContent = 'Recording...';
        document.getElementById('recordTimer').classList.remove('hidden');

        // Timer
        recordingInterval = setInterval(() => {
            recordingSeconds++;
            const mins = String(Math.floor(recordingSeconds / 60)).padStart(2, '0');
            const secs = String(recordingSeconds % 60).padStart(2, '0');
            document.getElementById('recordTimer').textContent = `${mins}:${secs}`;
        }, 1000);

    } catch (err) {
        console.error('Microphone access denied:', err);
        showError('Microphone access denied. Please allow microphone access and try again.');
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    isRecording = false;
    clearInterval(recordingInterval);

    // Update UI
    const btn = document.getElementById('recordBtn');
    btn.classList.remove('recording');
    document.getElementById('micIcon').classList.remove('hidden');
    document.getElementById('stopIcon').classList.add('hidden');
    document.getElementById('recordLabel').textContent = 'Click to Record';
    document.getElementById('recordTimer').classList.add('hidden');
}


// --- File Upload ---
function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) handleFile(file);
}

function handleFile(file) {
    const allowedTypes = ['audio/wav', 'audio/wave', 'audio/x-wav', 'audio/mpeg',
                          'audio/mp3', 'audio/webm', 'audio/ogg', 'audio/mp4',
                          'audio/x-m4a', 'audio/m4a'];
    const allowedExts = ['.wav', '.mp3', '.webm', '.ogg', '.m4a'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowedTypes.includes(file.type) && !allowedExts.includes(ext)) {
        showError('Unsupported file format. Please use .wav, .mp3, .webm, or .m4a');
        return;
    }

    setAudioBlob(file, file.name);
}

function setAudioBlob(blob, name) {
    audioBlob = blob;
    audioFileName = name;

    // Show file info
    document.getElementById('fileInfo').classList.remove('hidden');
    document.getElementById('fileName').textContent = name;

    // Show audio player
    const player = document.getElementById('inputAudioPlayer');
    player.classList.remove('hidden');
    player.src = URL.createObjectURL(blob);

    // Enable process button
    document.getElementById('processBtn').disabled = false;

    // Hide previous results
    hideResults();
    hideError();
}

function clearAudio() {
    audioBlob = null;
    audioFileName = '';

    document.getElementById('fileInfo').classList.add('hidden');
    document.getElementById('inputAudioPlayer').classList.add('hidden');
    document.getElementById('inputAudioPlayer').src = '';
    document.getElementById('processBtn').disabled = true;
    document.getElementById('fileInput').value = '';

    hideResults();
}


// --- Process Audio ---
async function processAudio() {
    if (!audioBlob) {
        showError('Please record or upload an audio file first.');
        return;
    }

    const geminiKey = document.getElementById('geminiKey').value.trim();
    const targetLang = document.getElementById('targetLang').value;

    // Prepare form data
    const formData = new FormData();
    formData.append('audio', audioBlob, audioFileName);
    formData.append('mode', currentMode);
    formData.append('gemini_key', geminiKey);
    formData.append('target_lang', targetLang);

    // UI: show pipeline, disable button
    showPipeline();
    hideResults();
    hideError();

    const processBtn = document.getElementById('processBtn');
    processBtn.classList.add('loading');
    processBtn.querySelector('span').textContent = 'Processing...';
    processBtn.disabled = true;

    // Animate pipeline stages
    setStage('stt', 'active');
    setPipelineStatus('Transcribing audio with Whisper...');

    try {
        const response = await fetch('/api/pipeline', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        // Update pipeline visualization
        animatePipelineCompletion(data);

        // Show results
        setTimeout(() => displayResults(data), 600);

    } catch (err) {
        console.error('Pipeline error:', err);
        showError(`Pipeline failed: ${err.message}. Make sure the server is running.`);
        resetPipeline();
    } finally {
        processBtn.classList.remove('loading');
        processBtn.querySelector('span').textContent = 'Process Audio';
        processBtn.disabled = false;
    }
}


// --- Pipeline Visualization ---
function showPipeline() {
    document.getElementById('pipelineSection').classList.remove('hidden');
    // Reset all stages
    ['stt', 'processing', 'llm', 'tts'].forEach(stage => {
        const el = document.getElementById(`stage-${stage}`);
        el.className = 'pipeline-stage';
    });
}

function setStage(stage, status) {
    const el = document.getElementById(`stage-${stage}`);
    el.className = `pipeline-stage ${status}`;
}

function setPipelineStatus(text) {
    document.getElementById('pipelineStatus').textContent = text;
}

function animatePipelineCompletion(data) {
    const stages = ['stt', 'processing', 'llm', 'tts'];
    const messages = [
        'Speech-to-Text complete',
        'Text processing complete',
        'LLM response generated',
        'Text-to-Speech complete'
    ];

    stages.forEach((stage, i) => {
        setTimeout(() => {
            const stageData = data.stages?.[stage];
            const status = stageData?.status;
            if (status === 'success' || status === 'fallback') {
                setStage(stage, 'done');
            } else if (status === 'error') {
                setStage(stage, 'error');
            } else {
                setStage(stage, 'done');
            }
            if (i < stages.length - 1) {
                setStage(stages[i + 1], 'active');
            }
            setPipelineStatus(messages[i]);
        }, i * 150);
    });

    setTimeout(() => {
        setPipelineStatus(
            data.status === 'success'
                ? `Pipeline complete (${data.total_latency_ms}ms)`
                : `Pipeline finished with status: ${data.status}`
        );
    }, stages.length * 150);
}

function resetPipeline() {
    ['stt', 'processing', 'llm', 'tts'].forEach(stage => {
        setStage(stage, '');
    });
    setPipelineStatus('');
}


// --- Display Results ---
function displayResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    resultsSection.classList.remove('hidden');

    const stages = data.stages || {};

    // --- Transcript ---
    const stt = stages.stt || {};
    document.getElementById('transcriptText').textContent = stt.transcript || 'No transcript available';
    document.getElementById('sttLanguage').textContent = stt.language_name || stt.language || '';
    document.getElementById('sttLatency').textContent = stt.latency_ms ? `${stt.latency_ms}ms` : '';

    // --- Languages ---
    const proc = stages.processing || {};
    const langTagsEl = document.getElementById('languageTags');
    langTagsEl.innerHTML = '';
    (proc.detected_languages || []).forEach(lang => {
        const tag = document.createElement('span');
        tag.className = 'lang-tag';
        tag.innerHTML = `${lang.name || lang.lang} <span class="confidence">${(lang.confidence * 100).toFixed(0)}%</span>`;
        langTagsEl.appendChild(tag);
    });

    // Code-switching segments
    const csEl = document.getElementById('codeSwitchSegments');
    csEl.innerHTML = '';
    const segments = proc.code_switching_segments || [];
    if (segments.length > 1 || proc.is_code_switched) {
        const colors = ['rgba(102,126,234,0.12)', 'rgba(74,222,128,0.12)', 'rgba(251,191,36,0.12)',
                       'rgba(248,113,113,0.12)', 'rgba(168,85,247,0.12)'];
        const langColors = {};
        let colorIdx = 0;
        segments.forEach(seg => {
            if (!(seg.lang in langColors)) {
                langColors[seg.lang] = colors[colorIdx % colors.length];
                colorIdx++;
            }
            const el = document.createElement('span');
            el.className = 'cs-segment';
            el.style.background = langColors[seg.lang];
            el.innerHTML = `${seg.text}<span class="cs-lang">${seg.name || seg.lang}</span>`;
            csEl.appendChild(el);
        });
    }
    document.getElementById('procLatency').textContent = proc.latency_ms ? `${proc.latency_ms}ms` : '';

    // --- LLM Response ---
    const llm = stages.llm || {};
    document.getElementById('llmResponseText').textContent = llm.response || 'No response';
    document.getElementById('llmMode').textContent = llm.mode || currentMode;
    document.getElementById('llmLatency').textContent = llm.latency_ms ? `${llm.latency_ms}ms` : '';

    // --- Audio Response ---
    const tts = stages.tts || {};
    const audioPlayer = document.getElementById('responseAudioPlayer');
    if (tts.audio_url) {
        audioPlayer.src = tts.audio_url;
        audioPlayer.classList.remove('hidden');
        document.getElementById('resultAudio').classList.remove('hidden');
    } else {
        document.getElementById('resultAudio').classList.add('hidden');
    }
    document.getElementById('ttsLatency').textContent = tts.latency_ms ? `${tts.latency_ms}ms` : '';

    // --- Latency Bars ---
    const latencyBarsEl = document.getElementById('latencyBars');
    latencyBarsEl.innerHTML = '';
    const totalMs = data.total_latency_ms || 1;
    const stageLatencies = [
        { label: 'STT', ms: stt.latency_ms || 0, color: 'var(--accent)' },
        { label: 'Process', ms: proc.latency_ms || 0, color: 'var(--success)' },
        { label: 'LLM', ms: llm.latency_ms || 0, color: 'var(--accent-2)' },
        { label: 'TTS', ms: tts.latency_ms || 0, color: 'var(--warning)' },
    ];
    const maxMs = Math.max(...stageLatencies.map(s => s.ms), 1);

    stageLatencies.forEach(s => {
        const pct = Math.max((s.ms / maxMs) * 100, 2);
        const bar = document.createElement('div');
        bar.className = 'latency-bar';
        bar.innerHTML = `
            <span class="bar-label">${s.label}</span>
            <div class="bar-track">
                <div class="bar-fill" style="width: ${pct}%; background: ${s.color};"></div>
            </div>
            <span class="bar-value">${s.ms}ms</span>
        `;
        latencyBarsEl.appendChild(bar);
    });

    // Total
    const totalBar = document.createElement('div');
    totalBar.className = 'latency-bar';
    totalBar.innerHTML = `
        <span class="bar-label" style="color: var(--text-primary); font-weight: 700;">Total</span>
        <div class="bar-track">
            <div class="bar-fill" style="width: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2));"></div>
        </div>
        <span class="bar-value" style="color: var(--text-primary); font-weight: 700;">${totalMs}ms</span>
    `;
    latencyBarsEl.appendChild(totalBar);

    // Handle error statuses
    if (data.status === 'stt_failed') {
        showError('Speech-to-Text failed. The audio may be too short, corrupted, or in an unsupported format.');
    } else if (data.status === 'empty_transcript') {
        showError('No speech detected in the audio. Please try again with clearer audio.');
    }
}

function hideResults() {
    document.getElementById('resultsSection').classList.add('hidden');
}

function showError(message) {
    const errorCard = document.getElementById('errorCard');
    document.getElementById('errorMessage').textContent = message;
    errorCard.classList.remove('hidden');
}

function hideError() {
    document.getElementById('errorCard').classList.add('hidden');
}
