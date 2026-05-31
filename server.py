#!/usr/bin/env python3
import sys
import io
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
"""
Multilingual Voice Assistant - FastAPI Backend
===============================================
Pipeline: Audio -> STT (Whisper) -> Processing -> LLM (Gemini) -> TTS (gTTS) -> Audio
Supports: preserve code-switching, normalize, translate modes
Languages: Indonesian, English, Arabic + others
"""

import os

# Refresh PATH to pick up ffmpeg for pydub/whisper
import os

try:
    import imageio_ffmpeg
    import shutil
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_dir = os.path.dirname(ffmpeg_exe)
    ffmpeg_alias = os.path.join(ffmpeg_dir, "ffmpeg.exe")
    if not os.path.exists(ffmpeg_alias):
        try:
            shutil.copyfile(ffmpeg_exe, ffmpeg_alias)
        except Exception:
            pass
    os.environ["PATH"] += os.pathsep + ffmpeg_dir
except ImportError:
    pass

machine_path = os.environ.get("Path", "")
ffmpeg_paths = [
    r"C:\Users\LENOVO\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin",
    r"C:\ffmpeg\bin",
    r"C:\Program Files\ffmpeg\bin",
    os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Links"),
]
for p in ffmpeg_paths:
    if p not in machine_path:
        os.environ["Path"] = p + ";" + os.environ.get("Path", "")

import json
import time
import re
import unicodedata
import uuid
import logging
import traceback
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import whisper
from gtts import gTTS
from pydub import AudioSegment
from langdetect import detect_langs as _detect_langs

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs" / "web_audio"
LOG_DIR = BASE_DIR / "logs"
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = BASE_DIR / "Data"
WEB_LOG_FILE = LOG_DIR / "web_pipeline_logs.json"
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")

# Create directories
for d in [UPLOAD_DIR, OUTPUT_DIR, LOG_DIR, STATIC_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VoiceAssistant")

# ---------------------------------------------------------------------------
# Load Whisper model at startup
# ---------------------------------------------------------------------------
logger.info(f"Loading Whisper model: {WHISPER_MODEL_SIZE}...")
whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
logger.info("Whisper model loaded successfully")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="Multilingual Voice Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Language mapping for TTS
# ---------------------------------------------------------------------------
LANG_MAP_TTS = {
    "id": "id", "ms": "id", "en": "en", "ar": "ar",
    "zh-cn": "zh-CN", "zh-tw": "zh-TW", "ja": "ja", "ko": "ko",
    "hi": "hi", "de": "de", "fr": "fr", "es": "es", "pt": "pt",
    "ru": "ru", "nl": "nl", "it": "it", "tr": "tr", "vi": "vi",
    "th": "th", "tl": "tl", "jw": "jw", "su": "su",
}

LANG_NAMES = {
    "id": "Indonesian", "en": "English", "ar": "Arabic", "ms": "Malay",
    "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese", "ko": "Korean", "hi": "Hindi", "de": "German",
    "fr": "French", "es": "Spanish", "pt": "Portuguese", "ru": "Russian",
    "nl": "Dutch", "it": "Italian", "tr": "Turkish", "vi": "Vietnamese",
    "th": "Thai", "tl": "Tagalog", "jw": "Javanese", "su": "Sundanese",
    "hr": "Croatian", "so": "Somali", "sw": "Swahili", "ca": "Catalan",
}


# ============================================================================
# STAGE 1: Speech-to-Text
# ============================================================================
def stt_transcribe(audio_path: str) -> dict:
    """Transcribe audio using Whisper."""
    result = {"status": "error", "transcript": "", "language": "", "language_name": "",
              "duration_seconds": 0.0, "latency_ms": 0, "error": None}
    try:
        start = time.time()
        # Get duration
        try:
            audio = AudioSegment.from_file(audio_path)
            result["duration_seconds"] = round(len(audio) / 1000.0, 2)
        except Exception:
            pass

        transcription = whisper_model.transcribe(str(audio_path), verbose=False, task="transcribe")
        elapsed = (time.time() - start) * 1000

        result["transcript"] = transcription.get("text", "").strip()
        result["language"] = transcription.get("language", "unknown")
        result["language_name"] = LANG_NAMES.get(result["language"], result["language"])
        result["latency_ms"] = round(elapsed)
        result["status"] = "success"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"STT failed: {result['error']}")
    return result


# ============================================================================
# STAGE 2: Text Processing
# ============================================================================
def normalize_text(text: str) -> str:
    """Unicode normalization + cleanup."""
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def detect_languages(text: str) -> list:
    """Detect languages in text."""
    try:
        detections = _detect_langs(text)
        return [{"lang": str(d.lang), "name": LANG_NAMES.get(str(d.lang), str(d.lang)),
                 "confidence": round(d.prob, 4)} for d in detections]
    except Exception:
        return [{"lang": "unknown", "name": "Unknown", "confidence": 0.0}]


def identify_code_switching(text: str) -> list:
    """Identify code-switching segments."""
    segments = []
    chunks = re.split(r"(?<=[.!?;])\s+|\s*,\s*", text)
    chunks = [c.strip() for c in chunks if c.strip() and len(c.strip()) > 2]
    if not chunks:
        return [{"text": text, "lang": "unknown", "name": "Unknown"}]

    for chunk in chunks:
        try:
            detected = _detect_langs(chunk)
            lang = str(detected[0].lang) if detected else "unknown"
        except Exception:
            lang = "unknown"
        segments.append({"text": chunk, "lang": lang, "name": LANG_NAMES.get(lang, lang)})

    # Merge consecutive same-language segments
    merged = []
    for seg in segments:
        if merged and merged[-1]["lang"] == seg["lang"]:
            merged[-1]["text"] += " " + seg["text"]
        else:
            merged.append(dict(seg))
    return merged


def process_text(raw_text: str) -> dict:
    """Full text processing pipeline."""
    result = {"status": "error", "normalized_text": "", "detected_languages": [],
              "code_switching_segments": [], "is_code_switched": False, "latency_ms": 0, "error": None}
    try:
        start = time.time()
        normalized = normalize_text(raw_text)
        result["normalized_text"] = normalized
        if normalized:
            result["detected_languages"] = detect_languages(normalized)
            result["code_switching_segments"] = identify_code_switching(normalized)
            result["is_code_switched"] = len(set(s["lang"] for s in result["code_switching_segments"] if s["lang"] != "unknown")) > 1
        result["latency_ms"] = round((time.time() - start) * 1000)
        result["status"] = "success"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"Processing failed: {result['error']}")
    return result


# ============================================================================
# STAGE 3: LLM (Gemini)
# ============================================================================
def build_prompt(text: str, detected_langs: list, mode: str, target_lang: str = "id") -> str:
    """Build context-aware prompt for the voice assistant."""
    target_name = LANG_NAMES.get(target_lang, "Indonesian")
    lang_info = ", ".join([f"{d.get('name', d['lang'])} ({d['confidence']:.0%})" for d in detected_langs])

    return (
        "You are a highly capable, friendly, and natural conversational voice assistant. "
        "First, mentally analyze the context, intent, and true meaning of what the user is saying. "
        "Your final output MUST be in strict JSON format with exactly two keys: "
        f"\"normalized_transcript\" (A direct, exact translation of the user's input into clear, formal {target_name}. DO NOT answer or reply to the user here. Just translate what the user said.), and "
        f"\"spoken_response\" (Your actual answer/reply to the user. Make it highly contextual, empathetic, and human-like. Respond ONLY in {target_name}). "
        "Do not output markdown, only the raw JSON dictionary.\n"
        f"Detected languages in their speech: {lang_info}.\n\n"
        f"User said: \"{text}\"\n\nJSON Output:"
    )


def query_llm(text: str, detected_langs: list, mode: str,
              api_key: str = "", target_lang: str = "en") -> dict:
    """Query Gemini LLM for a response."""
    result = {"status": "error", "mode": mode, "prompt": "", "response": "",
              "latency_ms": 0, "error": None, "normalized_transcript": text}

    prompt = build_prompt(text, detected_langs, mode, target_lang)
    result["prompt"] = prompt
    
    # Fallback to .env API key if not provided by UI
    import os
    from dotenv import load_dotenv
    load_dotenv(override=True)
    if not api_key:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)

            start = time.time()
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            elapsed = (time.time() - start) * 1000

            import json
            import re
            raw_text = response.text.strip()
            if raw_text.startswith("```"):
                raw_text = re.sub(r"^```(json)?\n?|\n?```$", "", raw_text).strip()
            
            try:
                parsed = json.loads(raw_text)
                result["response"] = parsed.get("spoken_response", raw_text)
                result["normalized_transcript"] = parsed.get("normalized_transcript", text)
            except Exception:
                result["response"] = raw_text
                result["normalized_transcript"] = text

            result["latency_ms"] = round(elapsed)
            result["status"] = "success"
            return result
        except Exception as e:
            result["error"] = f"Gemini API error: {type(e).__name__}: {str(e)}"
            logger.warning(f"LLM failed: {result['error']}")

    # Fallback when no API key is present
    logger.info("LLM using fallback mode")
    start = time.time()
    
    # Generic conversational mock response
    mock_responses = {
        "flight": "Baik, saya akan membantu Anda menjadwalkan penerbangan tersebut.",
        "schedule": "Tentu, mari kita atur jadwalnya bersama-sebentar ya.",
        "umrah": "Tentu, untuk persiapan Umrah, pastikan Anda membawa perlengkapan dokumen dan ibadah.",
        "visa": "Untuk pengajuan visa, Anda bisa menyiapkan paspor dan dokumen identitas pendukung.",
    }
    
    response_text = "Baik, saya mengerti. Saya akan segera membantu Anda memproses hal tersebut."
    for key, val in mock_responses.items():
        if key.lower() in text.lower():
            response_text = val
            break
            
    if api_key and result.get("error"):
        # The key was provided but failed (e.g. Quota Exceeded)
        result["response"] = f"{response_text} [Peringatan: API Key Gemini Anda gagal digunakan (Error: {result['error']}). Pastikan kuota/limit gratis Anda belum habis di Google AI Studio.]"
    else:
        # No key was provided
        result["response"] = f"{response_text} (Harap masukkan API Key Gemini di Settings agar saya bisa berpikir lebih pintar dan spesifik!)"
    
    result["latency_ms"] = round((time.time() - start) * 1000)
    result["status"] = "fallback"
    return result


# ============================================================================
# STAGE 4: Text-to-Speech
# ============================================================================
def text_to_speech(text: str, target_lang: str, output_id: str) -> dict:
    """Convert text to speech using gTTS."""
    result = {"status": "error", "audio_url": "", "audio_path": "",
              "latency_ms": 0, "error": None}
    try:
        start = time.time()

        # Determine TTS language
        lang = LANG_MAP_TTS.get(target_lang, "id")

        # Clean text for TTS (remove fallback markers)
        clean_text = re.sub(r"\[.*?\]", "", text).strip()
        if not clean_text:
            clean_text = text

        # Generate speech
        tts = gTTS(text=clean_text, lang=lang, slow=False)
        mp3_path = OUTPUT_DIR / f"{output_id}_response.mp3"
        wav_path = OUTPUT_DIR / f"{output_id}_response.wav"

        tts.save(str(mp3_path))

        # Convert to WAV
        try:
            audio = AudioSegment.from_mp3(str(mp3_path))
            audio.export(str(wav_path), format="wav")
            mp3_path.unlink(missing_ok=True)
            result["audio_path"] = str(wav_path)
            result["audio_url"] = f"/outputs/web_audio/{output_id}_response.wav"
        except Exception:
            result["audio_path"] = str(mp3_path)
            result["audio_url"] = f"/outputs/web_audio/{output_id}_response.mp3"

        result["latency_ms"] = round((time.time() - start) * 1000)
        result["status"] = "success"
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"TTS failed: {result['error']}")
    return result


# ============================================================================
# Web Log Management
# ============================================================================
def load_web_logs() -> list:
    """Load existing web pipeline logs."""
    if WEB_LOG_FILE.exists():
        try:
            with open(WEB_LOG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_web_log(entry: dict):
    """Append a log entry and save."""
    logs = load_web_logs()
    logs.append(entry)
    # Keep last 500 entries
    if len(logs) > 500:
        logs = logs[-500:]
    with open(WEB_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(logs, f, indent=2, ensure_ascii=False)


# ============================================================================
# API Endpoints
# ============================================================================
@app.get("/")
async def serve_index():
    """Redirect to Gradio UI."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/gradio")


@app.post("/api/pipeline")
async def run_pipeline(
    audio: UploadFile = File(...),
    mode: str = Form("preserve"),
    gemini_key: str = Form(""),
    target_lang: str = Form("en"),
):
    """Run the full Speech-to-Speech pipeline on uploaded audio."""
    request_id = str(uuid.uuid4())[:8]
    logger.info(f"[{request_id}] Pipeline request: mode={mode}, file={audio.filename}")

    entry = {
        "id": request_id,
        "timestamp": datetime.now().isoformat(),
        "filename": audio.filename,
        "mode": mode,
        "stages": {},
        "evaluation_metrics": {
            "stt_wer": None,
            "stt_cer": None,
            "llm_response_quality": None,
            "tts_naturalness": None,
            "overall_intelligibility": None
        },
        "total_latency_ms": 0,
        "status": "error",
    }
    total_start = time.time()

    try:
        # --- Save uploaded file ---
        ext = Path(audio.filename).suffix.lower() if audio.filename else ".wav"
        upload_path = UPLOAD_DIR / f"{request_id}{ext}"
        content = await audio.read()
        with open(upload_path, "wb") as f:
            f.write(content)

        # --- Convert to WAV if needed ---
        wav_path = upload_path
        if ext not in (".wav",):
            try:
                audio_seg = AudioSegment.from_file(str(upload_path))
                wav_path = UPLOAD_DIR / f"{request_id}.wav"
                audio_seg.export(str(wav_path), format="wav")
                logger.info(f"[{request_id}] Converted {ext} -> .wav")
            except Exception as e:
                logger.warning(f"[{request_id}] Conversion failed: {e}, using original")
                wav_path = upload_path

        # --- STAGE 1: STT ---
        logger.info(f"[{request_id}] Stage 1: STT")
        stt_result = stt_transcribe(str(wav_path))
        entry["stages"]["stt"] = stt_result

        if stt_result["status"] != "success":
            entry["status"] = "stt_failed"
            entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
            save_web_log(entry)
            return JSONResponse(entry, status_code=200)

        transcript = stt_result["transcript"]
        if not transcript or not transcript.strip():
            entry["status"] = "empty_transcript"
            entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
            save_web_log(entry)
            return JSONResponse(entry, status_code=200)

        # --- STAGE 2: Processing ---
        logger.info(f"[{request_id}] Stage 2: Processing")
        proc_result = process_text(transcript)
        entry["stages"]["processing"] = proc_result

        if proc_result["status"] != "success":
            proc_result["normalized_text"] = transcript
            proc_result["detected_languages"] = [
                {"lang": stt_result["language"], "name": stt_result["language_name"], "confidence": 1.0}
            ]

        # --- STAGE 3: LLM ---
        logger.info(f"[{request_id}] Stage 3: LLM (mode={mode})")
        llm_result = query_llm(
            proc_result["normalized_text"],
            proc_result["detected_languages"],
            mode,
            api_key=gemini_key,
            target_lang=target_lang,
        )
        entry["stages"]["llm"] = llm_result

        response_text = llm_result["response"]
        if not response_text:
            response_text = proc_result["normalized_text"]
            llm_result["response"] = response_text
            
        # Overwrite the STT transcript in the UI with the LLM's beautifully translated/normalized transcript
        if llm_result.get("normalized_transcript"):
            entry["stages"]["stt"]["transcript"] = llm_result["normalized_transcript"]

        # --- STAGE 4: TTS ---
        logger.info(f"[{request_id}] Stage 4: TTS")
        tts_result = text_to_speech(
            response_text,
            target_lang,
            request_id,
        )
        entry["stages"]["tts"] = tts_result

        # --- Finalize ---
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
        all_ok = all(
            entry["stages"].get(s, {}).get("status") in ("success", "fallback")
            for s in ["stt", "processing", "llm", "tts"]
        )
        entry["status"] = "success" if all_ok else "partial"

        logger.info(f"[{request_id}] Pipeline complete: {entry['status']} ({entry['total_latency_ms']}ms)")

        # Clean up upload
        try:
            upload_path.unlink(missing_ok=True)
            if wav_path != upload_path:
                wav_path.unlink(missing_ok=True)
        except Exception:
            pass

    except Exception as e:
        entry["status"] = "error"
        entry["error"] = f"{type(e).__name__}: {str(e)}"
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
        logger.error(f"[{request_id}] Pipeline error: {traceback.format_exc()}")

    save_web_log(entry)
    return JSONResponse(entry)


@app.get("/api/logs")
async def get_logs(limit: int = 50):
    """Get recent pipeline logs."""
    logs = load_web_logs()
    return JSONResponse(logs[-limit:])


@app.get("/api/data-files")
async def list_data_files():
    """List available audio files in the Data directory."""
    if not DATA_DIR.exists():
        return JSONResponse([])
    files = sorted(
        [{"name": f.name, "size_bytes": f.stat().st_size}
         for f in DATA_DIR.glob("*.wav")],
        key=lambda x: x["name"].lower()
    )
    return JSONResponse(files)


@app.post("/api/pipeline-from-data")
async def run_pipeline_from_data(
    filename: str = Form(...),
    mode: str = Form("preserve"),
    gemini_key: str = Form(""),
    target_lang: str = Form("en"),
):
    """Run pipeline on a file from the Data directory."""
    file_path = DATA_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    # Read the file and forward to pipeline
    with open(file_path, "rb") as f:
        content = f.read()

    request_id = str(uuid.uuid4())[:8]
    upload_path = UPLOAD_DIR / f"{request_id}.wav"
    with open(upload_path, "wb") as f:
        f.write(content)

    # Create a fake UploadFile-like flow
    entry = {
        "id": request_id,
        "timestamp": datetime.now().isoformat(),
        "filename": filename,
        "mode": mode,
        "stages": {},
        "total_latency_ms": 0,
        "status": "error",
    }
    total_start = time.time()

    try:
        stt_result = stt_transcribe(str(upload_path))
        entry["stages"]["stt"] = stt_result

        if stt_result["status"] != "success" or not stt_result["transcript"].strip():
            entry["status"] = "stt_failed" if stt_result["status"] != "success" else "empty_transcript"
            entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
            save_web_log(entry)
            return JSONResponse(entry)

        proc_result = process_text(stt_result["transcript"])
        entry["stages"]["processing"] = proc_result
        if proc_result["status"] != "success":
            proc_result["normalized_text"] = stt_result["transcript"]
            proc_result["detected_languages"] = [{"lang": stt_result["language"],
                                                   "name": stt_result["language_name"], "confidence": 1.0}]

        llm_result = query_llm(proc_result["normalized_text"], proc_result["detected_languages"],
                               mode, api_key=gemini_key, target_lang=target_lang)
        entry["stages"]["llm"] = llm_result
        response_text = llm_result["response"] or proc_result["normalized_text"]

        tts_result = text_to_speech(response_text, target_lang, request_id)
        entry["stages"]["tts"] = tts_result

        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
        all_ok = all(entry["stages"].get(s, {}).get("status") in ("success", "fallback")
                     for s in ["stt", "processing", "llm", "tts"])
        entry["status"] = "success" if all_ok else "partial"

    except Exception as e:
        entry["status"] = "error"
        entry["error"] = str(e)
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)

    try:
        upload_path.unlink(missing_ok=True)
    except Exception:
        pass

    save_web_log(entry)
    return JSONResponse(entry)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "whisper_model": WHISPER_MODEL_SIZE, "timestamp": datetime.now().isoformat()}


# Mount static directories
app.mount("/outputs/web_audio", StaticFiles(directory=str(OUTPUT_DIR)), name="web_audio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ============================================================================
# Gradio UI Integration
# ============================================================================
import gradio as gr

def gradio_process(audio_mic, audio_upload, gemini_key, target_lang):
    if "(" in target_lang and target_lang.endswith(")"):
        lang_code = target_lang.split("(")[-1].strip(")")
    else:
        lang_code = "id"

    audio_path = audio_mic if audio_mic else audio_upload
    if not audio_path:
        return "No audio provided.", "No response.", "No detection", None

    req_id = str(uuid.uuid4())[:8]
    
    stt = stt_transcribe(audio_path)
    if stt["status"] != "success":
        return f"STT Error: {stt.get('error', 'Unknown')}", "Failed", "None", None
    
    transcript = stt["transcript"]
    proc = process_text(transcript)
    
    llm = query_llm(
        proc["normalized_text"],
        proc["detected_languages"],
        "translate",
        api_key=gemini_key,
        target_lang=lang_code
    )
    
    final_transcript = llm.get("normalized_transcript", proc["normalized_text"])
    response = llm.get("response", proc["normalized_text"])
    
    tts = text_to_speech(response, lang_code, req_id)
    audio_out = tts["audio_path"] if tts["status"] == "success" else None
    
    lang_info = ", ".join([f"{l['name']} ({l['confidence']*100:.0f}%)" for l in proc["detected_languages"]])
    
    return final_transcript, response, lang_info, audio_out

# Advanced Premium CSS for Gradio
css_code = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
    background-color: #05050a !important;
    background-image: 
        radial-gradient(circle at 15% 50%, rgba(59, 130, 246, 0.12), transparent 40%),
        radial-gradient(circle at 85% 30%, rgba(168, 85, 247, 0.12), transparent 40%);
    background-attachment: fixed;
    color: #f1f5f9 !important;
}

/* Glassmorphism panels */
.glass-panel {
    background: rgba(18, 18, 25, 0.6) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 24px !important;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.4) !important;
    padding: 24px !important;
    margin-bottom: 20px !important;
    transition: transform 0.4s ease, box-shadow 0.4s ease, border-color 0.4s ease;
}

.glass-panel:hover {
    border-color: rgba(59, 130, 246, 0.3) !important;
    box-shadow: 0 15px 50px rgba(0, 0, 0, 0.5), 0 0 20px rgba(59, 130, 246, 0.1) !important;
    transform: translateY(-2px);
}

/* Header Styling */
.header-container {
    padding: 50px 20px 40px;
    text-align: center;
    position: relative;
}

.header-glow {
    font-size: 3.5rem;
    font-weight: 800;
    margin-bottom: 12px;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6, #f43f5e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 25px rgba(139, 92, 246, 0.3));
    letter-spacing: -1.5px;
}

.subtitle {
    font-size: 1rem;
    color: #94a3b8;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
}

/* Button Styling */
.gr-button-primary {
    background: linear-gradient(135deg, #2563eb, #6366f1) !important;
    border: none !important;
    box-shadow: 0 8px 25px rgba(37, 99, 235, 0.4) !important;
    border-radius: 16px !important;
    font-weight: 700 !important;
    font-size: 1.1rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    color: white !important;
    padding: 14px !important;
}

.gr-button-primary:hover {
    transform: translateY(-3px) scale(1.01) !important;
    box-shadow: 0 12px 30px rgba(37, 99, 235, 0.6), 0 0 20px rgba(99, 102, 241, 0.4) !important;
    background: linear-gradient(135deg, #3b82f6, #818cf8) !important;
}

/* Input Fields */
input, textarea, .gr-dropdown {
    background-color: rgba(0, 0, 0, 0.3) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 14px !important;
    color: #f8fafc !important;
    font-size: 0.95rem !important;
    transition: all 0.3s ease !important;
}

input:focus, textarea:focus, .gr-dropdown:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.2) !important;
    background-color: rgba(0, 0, 0, 0.5) !important;
}

/* Headings inside blocks */
h3 {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 12px;
    margin-bottom: 20px !important;
    display: inline-block;
}

/* Custom Audio Player */
audio {
    border-radius: 12px !important;
    width: 100% !important;
}
    font-weight: bold !important;
    border-radius: 8px !important;
}
.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.6) !important;
}
h1 {
    background: -webkit-linear-gradient(45deg, #7c3aed, #01C6FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
"""

audio_kwargs = {}
try:
    if hasattr(gr, "WaveformOptions"):
        audio_kwargs["waveform_options"] = gr.WaveformOptions(
            waveform_color="#7c3aed",
            waveform_progress_color="#01C6FF",
            show_recording_waveform=True,
            show_controls=True
        )
except:
    pass

# Build Gradio UI
with gr.Blocks(title="NEXUS Multilingual Voice AI", theme=gr.themes.Base(), css=custom_css) as gradio_app:
    gr.HTML("""
    <div style="text-align: center; margin-bottom: 2rem; margin-top: 1rem;">
        <h1 style="margin-bottom: 0; font-size: 2.5rem; font-weight: 800;">🌐 NEXUS Voice Assistant Multibahasa</h1>
        <p style="color: #8b949e; font-size: 1.1rem;">Pipeline Speech-to-Speech Interaktif</p>
    </div>
    """)
    
    with gr.Row():
        # Left Column (Input & Settings)
        with gr.Column(scale=4):
            with gr.Group(elem_classes="glass-panel"):
                gr.Markdown("### ⚙️ Engine Configuration")
                with gr.Row():
                    gemini_key = gr.Textbox(label="Gemini API Key", placeholder="Enter Valid API Key...", type="password", scale=2)
                    choices = [f"{name} ({code})" for code, name in LANG_NAMES.items() if code in ["id", "en", "ar", "zh-cn", "ja", "ko", "fr", "es", "de", "ru"]]
                    target_lang = gr.Dropdown(choices=choices, value="Indonesian (id)", label="🌐 Target Language", scale=1)

            with gr.Group(elem_classes="glass-panel"):
                gr.Markdown("### 🎙️ Audio Input Studio")
                with gr.Tabs():
                    with gr.Tab("Record (Mic)"):
                        audio_mic = gr.Audio(source="microphone", type="filepath", label="Record Audio", **audio_kwargs)
                    with gr.Tab("Upload File"):
                        audio_upload = gr.Audio(source="upload", type="filepath", label="Upload Audio File", **audio_kwargs)
                gr.HTML("<br>")
                process_btn = gr.Button("🚀 INITIALIZE PROCESSING", elem_classes="primary-btn", size="lg")

        # Right Column (Results)
        with gr.Column(scale=5):
            with gr.Group(elem_classes="glass-panel"):
                gr.Markdown("### 📊 Inference Results")
                lang_out = gr.Textbox(label="🌍 Detected Languages & Confidence", lines=1)
                transcript_out = gr.Textbox(label="📝 Normalized Transcript (Formal Translation)", lines=3)
                response_out = gr.Textbox(label="🤖 AI Neural Response", lines=4)
                
            with gr.Group(elem_classes="glass-panel"):
                gr.Markdown("### 🔊 Synthesized Audio")
                audio_out = gr.Audio(label="Voice Output", **audio_kwargs)

    process_btn.click(
        fn=gradio_process,
        inputs=[audio_mic, audio_upload, gemini_key, target_lang],
        outputs=[transcript_out, response_out, lang_out, audio_out]
    )

app = gr.mount_gradio_app(app, gradio_app, path="/gradio")

# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("  NEXUS MULTILINGUAL VOICE AI")
    print("  Open http://localhost:8080 in your browser")
    print("=" * 60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
