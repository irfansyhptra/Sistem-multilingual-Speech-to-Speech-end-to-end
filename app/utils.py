import os
import re
import time
import json
import logging
import unicodedata
from pathlib import Path
from pydub import AudioSegment
from langdetect import detect_langs as _detect_langs

# Configure logger
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("utils")

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = BASE_DIR / "app"
DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "log"
MODELS_DIR = BASE_DIR / "models"
COQUI_TTS_DIR = APP_DIR / "coqui_tts"

# Ensure directories exist
for d in [DATA_DIR, LOG_DIR, MODELS_DIR, COQUI_TTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Language Mappings
LANG_MAP_TTS = {
    "id": "id", "ms": "id", "en": "en", "ar": "ar",
    "zh-cn": "zh-cn", "ja": "ja", "ko": "ko", "fr": "fr", "es": "es"
}

LANG_NAMES = {
    "id": "Indonesian", "en": "English", "ar": "Arabic", "ms": "Malay",
    "zh-cn": "Chinese (Simplified)", "ja": "Japanese", "ko": "Korean",
    "fr": "French", "es": "Spanish"
}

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

    merged = []
    for seg in segments:
        if merged and merged[-1]["lang"] == seg["lang"]:
            merged[-1]["text"] += " " + seg["text"]
        else:
            merged.append(seg.copy())
    return merged

def process_text(text: str) -> dict:
    """Normalize, detect languages, and identify code-switching."""
    start = time.time()
    try:
        normalized = normalize_text(text)
        detected = detect_languages(normalized)
        cs_segments = identify_code_switching(normalized)
        
        return {
            "status": "success",
            "original_text": text,
            "normalized_text": normalized,
            "detected_languages": detected,
            "code_switching_segments": cs_segments,
            "latency_ms": round((time.time() - start) * 1000)
        }
    except Exception as e:
        logger.error(f"Text processing error: {e}")
        return {"status": "error", "error": str(e), "latency_ms": round((time.time() - start) * 1000)}

def format_audio_for_whisper(input_path: str, output_path: str) -> bool:
    """Whisper.cpp requires 16kHz WAV."""
    try:
        audio = AudioSegment.from_file(input_path)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(output_path, format="wav")
        return True
    except Exception as e:
        logger.error(f"Audio conversion failed: {e}")
        return False
