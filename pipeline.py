#!/usr/bin/env python3
import sys
import io
# Force UTF-8 output on Windows to avoid cp1252 encoding errors
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
"""
Multilingual Speech-to-Speech Pipeline
=======================================
Pipeline: Audio -> STT (Whisper) -> Text Processing -> LLM (Gemini) -> TTS (gTTS) -> Audio Output

Processes all WAV files in Data/ directory through the full pipeline.
Logs all intermediate results to logs/pipeline_logs.json.
"""

import os
import sys
import json
import time
import re
import unicodedata
import logging
import traceback
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Lazy / conditional imports – handled after dependency check
# ---------------------------------------------------------------------------
whisper = None
gTTS = None
AudioSegment = None
langdetect = None
detect_langs = None
genai = None
tqdm_module = None


def check_and_import_dependencies():
    """Import all required packages, returning True if all available."""
    global whisper, gTTS, AudioSegment, langdetect, detect_langs, genai, tqdm_module

    missing = []

    try:
        import whisper as _whisper
        whisper = _whisper
    except ImportError:
        missing.append("openai-whisper")

    try:
        from gtts import gTTS as _gTTS
        gTTS = _gTTS
    except ImportError:
        missing.append("gTTS")

    try:
        from pydub import AudioSegment as _AudioSegment
        AudioSegment = _AudioSegment
    except ImportError:
        missing.append("pydub")

    try:
        import langdetect as _langdetect
        from langdetect import detect_langs as _detect_langs
        langdetect = _langdetect
        detect_langs = _detect_langs
    except ImportError:
        missing.append("langdetect")

    try:
        from google import genai as _genai
        genai = _genai
    except ImportError:
        missing.append("google-genai")

    try:
        from tqdm import tqdm as _tqdm
        tqdm_module = _tqdm
    except ImportError:
        missing.append("tqdm")

    if missing:
        print(f"[ERROR] Missing packages: {', '.join(missing)}")
        print(f"  Run: pip install {' '.join(missing)}")
        return False
    return True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "Data"
OUTPUT_AUDIO_DIR = BASE_DIR / "outputs" / "audio"
LOG_DIR = BASE_DIR / "logs"
ANALYSIS_DIR = BASE_DIR / "analysis"
LOG_FILE = LOG_DIR / "pipeline_logs.json"
EVALUATION_FILE = ANALYSIS_DIR / "evaluation.json"

try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
LLM_MODE = os.environ.get("LLM_MODE", "preserve")  # preserve | normalize | translate
TARGET_LANG = os.environ.get("TARGET_LANG", "en")  # for translate mode
MAX_LLM_RETRIES = 3
LLM_RETRY_BACKOFF = 2  # seconds, multiplied each retry

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("S2S-Pipeline")


# ---------------------------------------------------------------------------
# Directory setup
# ---------------------------------------------------------------------------
def setup_directories():
    """Create all required output directories."""
    for d in [OUTPUT_AUDIO_DIR, LOG_DIR, ANALYSIS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output dirs ready: outputs/audio, logs, analysis")


# ============================================================================
# STAGE 1: Speech-to-Text (STT)
# ============================================================================
_whisper_model = None


def get_whisper_model():
    """Lazy-load Whisper model (load once, reuse)."""
    global _whisper_model
    if _whisper_model is None:
        logger.info(f"Loading Whisper model: {WHISPER_MODEL_SIZE}")
        _whisper_model = whisper.load_model(WHISPER_MODEL_SIZE)
        logger.info("Whisper model loaded successfully")
    return _whisper_model


def stt_transcribe(audio_path: Path) -> dict:
    """
    Transcribe an audio file using Whisper.

    Returns:
        dict with keys: status, transcript, whisper_language, duration_seconds, latency_ms
    """
    result = {
        "status": "error",
        "transcript": "",
        "whisper_language": "",
        "duration_seconds": 0.0,
        "latency_ms": 0,
        "error": None,
    }

    try:
        start = time.time()
        model = get_whisper_model()

        # Get audio duration
        try:
            audio = AudioSegment.from_file(str(audio_path))
            result["duration_seconds"] = round(len(audio) / 1000.0, 2)
        except Exception:
            pass  # duration is optional metadata

        # Transcribe
        transcription = model.transcribe(
            str(audio_path),
            verbose=False,
            task="transcribe",
        )

        elapsed = (time.time() - start) * 1000
        result["transcript"] = transcription.get("text", "").strip()
        result["whisper_language"] = transcription.get("language", "unknown")
        result["latency_ms"] = round(elapsed)
        result["status"] = "success"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"STT failed for {audio_path.name}: {result['error']}")

    return result


# ============================================================================
# STAGE 2: Text Processing
# ============================================================================
def normalize_text(text: str) -> str:
    """Apply Unicode normalization + whitespace cleanup."""
    # Unicode NFC normalization
    text = unicodedata.normalize("NFC", text)
    # Collapse multiple spaces/tabs/newlines
    text = re.sub(r"\s+", " ", text).strip()
    # Normalize quotes
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    # Remove zero-width characters
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    return text


def detect_languages(text: str) -> list:
    """Detect languages present in text using langdetect."""
    try:
        detections = detect_langs(text)
        return [{"lang": str(d.lang), "confidence": round(d.prob, 4)} for d in detections]
    except Exception:
        return [{"lang": "unknown", "confidence": 0.0}]


def identify_code_switching(text: str) -> list:
    """
    Attempt to identify code-switching segments by analyzing
    chunks of the text for language changes.
    """
    segments = []
    # Split on sentence boundaries or significant punctuation
    chunks = re.split(r"(?<=[.!?;])\s+|\s*,\s*", text)
    # Filter empty chunks
    chunks = [c.strip() for c in chunks if c.strip() and len(c.strip()) > 2]

    if not chunks:
        return [{"text": text, "lang": "unknown"}]

    for chunk in chunks:
        try:
            detected = detect_langs(chunk)
            lang = str(detected[0].lang) if detected else "unknown"
        except Exception:
            lang = "unknown"
        segments.append({"text": chunk, "lang": lang})

    # Merge consecutive segments with same language
    merged = []
    for seg in segments:
        if merged and merged[-1]["lang"] == seg["lang"]:
            merged[-1]["text"] += " " + seg["text"]
        else:
            merged.append(dict(seg))

    return merged


def process_text(raw_text: str) -> dict:
    """
    Full text processing: normalize, detect languages, identify code-switching.

    Returns:
        dict with keys: status, normalized_text, detected_languages,
                       code_switching_segments, latency_ms
    """
    result = {
        "status": "error",
        "normalized_text": "",
        "detected_languages": [],
        "code_switching_segments": [],
        "latency_ms": 0,
        "error": None,
    }

    try:
        start = time.time()

        normalized = normalize_text(raw_text)
        result["normalized_text"] = normalized

        if normalized:
            result["detected_languages"] = detect_languages(normalized)
            result["code_switching_segments"] = identify_code_switching(normalized)

        result["latency_ms"] = round((time.time() - start) * 1000)
        result["status"] = "success"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"Text processing failed: {result['error']}")

    return result


# ============================================================================
# STAGE 3: LLM
# ============================================================================
_gemini_client = None

def get_gemini_client():
    """Lazy-load Gemini client."""
    global _gemini_client
    if _gemini_client is None and GEMINI_API_KEY:
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized")
    return _gemini_client


def build_llm_prompt(text: str, detected_langs: list, mode: str) -> str:
    """Build prompt based on processing mode."""
    lang_info = ", ".join(
        [f"{d['lang']} ({d['confidence']:.0%})" for d in detected_langs if d.get("lang")]
    )

    base_context = (
        "You are a highly capable, friendly, and natural conversational voice assistant. "
        "The user's speech may be a mixture of up to 3 languages: Indonesian, English, and Arabic. "
        "First, mentally analyze the context, intent, and true meaning of what the user is saying. "
        "Your final output MUST be in strict JSON format with exactly two keys: "
        "\"normalized_transcript\" (the user's mixed input perfectly translated/normalized into clear, formal Indonesian), and "
        "\"spoken_response\" (your highly contextual, empathetic, human-like spoken response). "
        "Do not output markdown, only the raw JSON dictionary.\n"
        f"Detected languages in their speech: {lang_info}.\n\n"
    )

    if mode == "preserve":
        return (
            base_context +
            "IMPORTANT: For 'spoken_response', the user is code-switching. "
            "You MUST respond by mixing the same languages naturally, preserving "
            "the code-switching pattern seamlessly just like they did.\n\n"
            f"User said: \"{text}\"\n\nJSON Output:"
        )
    elif mode == "normalize":
        return (
            base_context +
            "IMPORTANT: Normalize the user's intent into Indonesian. "
            "For 'spoken_response', respond ONLY in Indonesian. Make it a natural Indonesian spoken response. "
            "Even if the user mixes Indonesian, English, and Arabic, your entire 'spoken_response' "
            "must be correctly localized and spoken in Indonesian only.\n\n"
            f"User said: \"{text}\"\n\nJSON Output:"
        )
    elif mode == "translate":
        return (
            base_context +
            f"For 'spoken_response', translate the user's message intent into {TARGET_LANG}, then respond helpfully "
            f"and naturally in {TARGET_LANG} only.\n\n"
            f"User said: \"{text}\"\n\nJSON Output:"
        )
    else:
        return base_context + f"User said: \"{text}\"\n\nJSON Output:"


def query_llm(processed_text: str, detected_langs: list, mode: str = "preserve") -> dict:
    """
    Send processed text to LLM (Gemini) and get response.

    Returns:
        dict with keys: status, mode, prompt, response, latency_ms
    """
    result = {
        "status": "error",
        "mode": mode,
        "prompt": "",
        "response": "",
        "latency_ms": 0,
        "error": None,
    }

    prompt = build_llm_prompt(processed_text, detected_langs, mode)
    result["prompt"] = prompt

    # --- Try Gemini API ---
    client = get_gemini_client()
    if client:
        for attempt in range(1, MAX_LLM_RETRIES + 1):
            try:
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
                    result["normalized_transcript"] = parsed.get("normalized_transcript", processed_text)
                except Exception:
                    result["response"] = raw_text
                    result["normalized_transcript"] = processed_text

                result["latency_ms"] = round(elapsed)
                result["status"] = "success"
                return result

            except Exception as e:
                result["error"] = f"Attempt {attempt}/{MAX_LLM_RETRIES}: {type(e).__name__}: {str(e)}"
                logger.warning(f"LLM attempt {attempt} failed: {e}")
                if attempt < MAX_LLM_RETRIES:
                    time.sleep(LLM_RETRY_BACKOFF * attempt)

    # --- Fallback: echo-processing (no LLM available or all retries failed) ---
    logger.info("LLM unavailable/failed — using fallback conversational mock")
    start = time.time()

    mock_responses = {
        "flight": "Baik, saya akan membantu Anda menjadwalkan penerbangan tersebut.",
        "fly": "Baik, saya akan membantu Anda menjadwalkan penerbangan tersebut.",
        "schedule": "Tentu, mari kita atur jadwalnya bersama-sebentar ya.",
        "jadwal": "Tentu, mari kita atur jadwalnya bersama-sebentar ya.",
        "umrah": "Tentu, untuk persiapan Umrah, pastikan Anda membawa perlengkapan dokumen dan ibadah.",
        "visa": "Untuk pengajuan visa, Anda bisa menyiapkan paspor dan dokumen identitas pendukung.",
    }
    
    response_text = "Baik, saya mengerti. Saya akan segera membantu Anda memproses hal tersebut."
    for key, val in mock_responses.items():
        if key.lower() in processed_text.lower():
            response_text = val
            break
            
    if GEMINI_API_KEY and result.get("error"):
        result["response"] = f"{response_text} [Peringatan: API Key Gemini gagal (Error: {result['error']})]"
    else:
        result["response"] = f"{response_text} (API Key required for dynamic AI)"

    result["latency_ms"] = round((time.time() - start) * 1000)
    result["status"] = "fallback"
    result["error"] = result.get("error", "No LLM API key configured") if not GEMINI_API_KEY else result.get("error")
    return result


# ============================================================================
# STAGE 4: Text-to-Speech (TTS)
# ============================================================================
# Map langdetect codes → gTTS-compatible language codes
LANG_MAP = {
    "id": "id",  # Indonesian
    "ms": "id",  # Malay → Indonesian (close enough)
    "en": "en",  # English
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "ja": "ja",
    "ko": "ko",
    "ar": "ar",
    "hi": "hi",
    "de": "de",
    "fr": "fr",
    "es": "es",
    "pt": "pt",
    "ru": "ru",
    "nl": "nl",
    "it": "it",
    "tr": "tr",
    "vi": "vi",
    "th": "th",
    "tl": "tl",  # Tagalog
    "jw": "jw",  # Javanese
    "su": "su",  # Sundanese
}


def get_tts_lang(detected_langs: list) -> str:
    """Get the best gTTS language code from detected languages."""
    if detected_langs:
        primary = detected_langs[0].get("lang", "en")
        return LANG_MAP.get(primary, primary)
    return "en"


def text_to_speech(text: str, detected_langs: list, output_path: Path) -> dict:
    """
    Convert text to speech using gTTS.

    Returns:
        dict with keys: status, output_path, latency_ms
    """
    result = {
        "status": "error",
        "output_path": "",
        "latency_ms": 0,
        "error": None,
    }

    try:
        start = time.time()

        lang = get_tts_lang(detected_langs)

        # Generate TTS
        tts_obj = gTTS(text=text, lang=lang, slow=False)

        # gTTS outputs MP3, so save as MP3 first then convert to WAV
        mp3_path = output_path.with_suffix(".mp3")
        tts_obj.save(str(mp3_path))

        # Convert MP3 → WAV using pydub
        try:
            audio = AudioSegment.from_mp3(str(mp3_path))
            audio.export(str(output_path), format="wav")
            # Clean up MP3
            mp3_path.unlink(missing_ok=True)
        except Exception:
            # If conversion fails, keep the MP3
            output_path = mp3_path

        elapsed = (time.time() - start) * 1000
        result["output_path"] = str(output_path)
        result["latency_ms"] = round(elapsed)
        result["status"] = "success"

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)}"
        logger.error(f"TTS failed: {result['error']}")

    return result


# ============================================================================
# PIPELINE ORCHESTRATOR
# ============================================================================
def run_pipeline(audio_path: Path, mode: str = "preserve") -> dict:
    """
    Run the full pipeline for a single audio file.

    Returns:
        Complete log entry dict.
    """
    filename = audio_path.name
    logger.info(f">> Processing: {filename}")

    entry = {
        "filename": filename,
        "timestamp": datetime.now().isoformat(),
        "stages": {},
        "evaluation_metrics": {
            "stt_wer": None,
            "stt_cer": None,
            "llm_response_quality": None,
            "tts_naturalness": None,
            "overall_intelligibility": None
        },
        "total_latency_ms": 0,
        "overall_status": "error",
    }

    total_start = time.time()

    # ------ STAGE 1: STT ------
    logger.info(f"  [1/4] STT — transcribing...")
    stt_result = stt_transcribe(audio_path)
    entry["stages"]["stt"] = stt_result

    if stt_result["status"] != "success":
        logger.error(f"  [FAIL] STT failed for {filename} -- skipping file")
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
        entry["overall_status"] = "stt_failed"
        return entry

    transcript = stt_result["transcript"]
    if not transcript or not transcript.strip():
        logger.warning(f"  [FAIL] Empty transcript for {filename} -- skipping LLM/TTS")
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)
        entry["overall_status"] = "empty_transcript"
        return entry

    logger.info(f"  [OK] STT: \"{transcript[:80]}{'...' if len(transcript) > 80 else ''}\"")

    # ------ STAGE 2: Text Processing ------
    logger.info(f"  [2/4] Processing — normalizing & detecting languages...")
    proc_result = process_text(transcript)
    entry["stages"]["processing"] = proc_result

    if proc_result["status"] != "success":
        logger.warning(f"  [FAIL] Processing failed -- using raw transcript")
        proc_result["normalized_text"] = transcript
        proc_result["detected_languages"] = [{"lang": stt_result["whisper_language"], "confidence": 1.0}]

    langs_str = ", ".join([d["lang"] for d in proc_result["detected_languages"]])
    logger.info(f"  [OK] Languages: {langs_str}")

    # ------ STAGE 3: LLM ------
    logger.info(f"  [3/4] LLM — generating response (mode={mode})...")
    llm_result = query_llm(
        proc_result["normalized_text"],
        proc_result["detected_languages"],
        mode,
    )
    entry["stages"]["llm"] = llm_result

    response_text = llm_result["response"]
    if not response_text:
        logger.warning(f"  [FAIL] LLM returned empty response -- using processed text")
        response_text = proc_result["normalized_text"]
        llm_result["response"] = response_text
        llm_result["status"] = "fallback_empty"

    if llm_result.get("normalized_transcript"):
        entry["stages"]["stt"]["transcript"] = llm_result["normalized_transcript"]

    logger.info(f"  [OK] LLM ({llm_result['status']}): \"{response_text[:80]}{'...' if len(response_text) > 80 else ''}\"")

    # ------ STAGE 4: TTS ------
    output_name = audio_path.stem + "_response.wav"
    output_path = OUTPUT_AUDIO_DIR / output_name

    logger.info(f"  [4/4] TTS — synthesizing speech...")
    tts_result = text_to_speech(
        response_text,
        proc_result["detected_languages"],
        output_path,
    )
    entry["stages"]["tts"] = tts_result

    if tts_result["status"] == "success":
        logger.info(f"  [OK] TTS saved: {tts_result['output_path']}")
    else:
        logger.error(f"  [FAIL] TTS failed -- text output preserved in logs")

    # ------ Wrap up ------
    entry["total_latency_ms"] = round((time.time() - total_start) * 1000)

    # Determine overall status
    stages_ok = all(
        entry["stages"].get(s, {}).get("status") in ("success", "fallback")
        for s in ["stt", "processing", "llm", "tts"]
    )
    entry["overall_status"] = "success" if stages_ok else "partial"

    logger.info(
        f"  [DONE] {filename} -- {entry['overall_status']} "
        f"({entry['total_latency_ms']}ms)"
    )
    return entry


# ============================================================================
# BATCH RUNNER
# ============================================================================
def get_audio_files() -> list:
    """Get all WAV files in the Data directory, sorted."""
    if not DATA_DIR.exists():
        logger.error(f"Data directory not found: {DATA_DIR}")
        return []

    files = sorted(DATA_DIR.glob("*.wav"), key=lambda p: p.name.lower())
    logger.info(f"Found {len(files)} WAV files in {DATA_DIR}")
    return files


def save_log_entry(entry: dict, all_logs: list):
    """Append log entry and save incrementally."""
    all_logs.append(entry)
    try:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(all_logs, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to write log file: {e}")


def generate_evaluation(all_logs: list):
    """Generate evaluation/summary metrics."""
    eval_data = {
        "generated_at": datetime.now().isoformat(),
        "total_files": len(all_logs),
        "summary": {
            "success": 0,
            "partial": 0,
            "stt_failed": 0,
            "empty_transcript": 0,
            "error": 0,
        },
        "stt_stats": {
            "avg_latency_ms": 0,
            "languages_detected": {},
        },
        "llm_stats": {
            "avg_latency_ms": 0,
            "modes_used": {},
            "fallback_count": 0,
        },
        "tts_stats": {
            "avg_latency_ms": 0,
            "success_count": 0,
            "failure_count": 0,
        },
        "overall": {
            "avg_total_latency_ms": 0,
            "total_duration_seconds": 0,
        },
    }

    stt_latencies = []
    llm_latencies = []
    tts_latencies = []
    total_latencies = []

    for entry in all_logs:
        status = entry.get("overall_status", "error")
        eval_data["summary"][status] = eval_data["summary"].get(status, 0) + 1
        total_latencies.append(entry.get("total_latency_ms", 0))

        stages = entry.get("stages", {})

        # STT stats
        stt = stages.get("stt", {})
        if stt.get("status") == "success":
            stt_latencies.append(stt.get("latency_ms", 0))
            lang = stt.get("whisper_language", "unknown")
            eval_data["stt_stats"]["languages_detected"][lang] = (
                eval_data["stt_stats"]["languages_detected"].get(lang, 0) + 1
            )

        # LLM stats
        llm = stages.get("llm", {})
        if llm.get("status") in ("success", "fallback"):
            llm_latencies.append(llm.get("latency_ms", 0))
            mode = llm.get("mode", "unknown")
            eval_data["llm_stats"]["modes_used"][mode] = (
                eval_data["llm_stats"]["modes_used"].get(mode, 0) + 1
            )
            if llm.get("status") == "fallback":
                eval_data["llm_stats"]["fallback_count"] += 1

        # TTS stats
        tts = stages.get("tts", {})
        if tts.get("status") == "success":
            tts_latencies.append(tts.get("latency_ms", 0))
            eval_data["tts_stats"]["success_count"] += 1
        elif "tts" in stages:
            eval_data["tts_stats"]["failure_count"] += 1

    # Compute averages
    if stt_latencies:
        eval_data["stt_stats"]["avg_latency_ms"] = round(sum(stt_latencies) / len(stt_latencies))
    if llm_latencies:
        eval_data["llm_stats"]["avg_latency_ms"] = round(sum(llm_latencies) / len(llm_latencies))
    if tts_latencies:
        eval_data["tts_stats"]["avg_latency_ms"] = round(sum(tts_latencies) / len(tts_latencies))
    if total_latencies:
        eval_data["overall"]["avg_total_latency_ms"] = round(
            sum(total_latencies) / len(total_latencies)
        )
        eval_data["overall"]["total_duration_seconds"] = round(
            sum(total_latencies) / 1000, 2
        )

    # Save evaluation
    try:
        with open(EVALUATION_FILE, "w", encoding="utf-8") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Evaluation saved to {EVALUATION_FILE}")
    except Exception as e:
        logger.error(f"Failed to write evaluation: {e}")

    return eval_data


def print_summary(eval_data: dict):
    """Print a formatted summary."""
    s = eval_data["summary"]
    print("\n" + "=" * 60)
    print("  PIPELINE EXECUTION SUMMARY")
    print("=" * 60)
    print(f"  Total files:        {eval_data['total_files']}")
    print(f"  [OK] Success:       {s.get('success', 0)}")
    print(f"  [~]  Partial:       {s.get('partial', 0)}")
    print(f"  [X]  STT failed:    {s.get('stt_failed', 0)}")
    print(f"  [X]  Empty transc:  {s.get('empty_transcript', 0)}")
    print(f"  [X]  Error:         {s.get('error', 0)}")
    print(f"  -----------------------------------")

    stt = eval_data["stt_stats"]
    print(f"  STT avg latency:    {stt['avg_latency_ms']}ms")
    print(f"  Languages found:    {dict(stt['languages_detected'])}")

    llm = eval_data["llm_stats"]
    print(f"  LLM avg latency:    {llm['avg_latency_ms']}ms")
    print(f"  LLM fallbacks:      {llm['fallback_count']}")

    tts = eval_data["tts_stats"]
    print(f"  TTS success:        {tts['success_count']}")
    print(f"  TTS failures:       {tts['failure_count']}")

    overall = eval_data["overall"]
    print(f"  -----------------------------------")
    print(f"  Avg latency/file:   {overall['avg_total_latency_ms']}ms")
    print(f"  Total runtime:      {overall['total_duration_seconds']}s")
    print("=" * 60 + "\n")


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("\n" + "=" * 60)
    print("  MULTILINGUAL SPEECH-TO-SPEECH PIPELINE")
    print("=" * 60)
    print(f"  Whisper model:  {WHISPER_MODEL_SIZE}")
    print(f"  LLM mode:       {LLM_MODE}")
    print(f"  Gemini API:     {'configured' if GEMINI_API_KEY else 'NOT SET (fallback mode)'}")
    print(f"  Data dir:       {DATA_DIR}")
    print(f"  Output dir:     {OUTPUT_AUDIO_DIR}")
    print("=" * 60 + "\n")

    # Check dependencies
    if not check_and_import_dependencies():
        sys.exit(1)

    # Setup
    setup_directories()

    # Get audio files
    audio_files = get_audio_files()
    if not audio_files:
        logger.error("No audio files found. Exiting.")
        sys.exit(1)

    # Process files
    all_logs = []
    progress = tqdm_module(audio_files, desc="Processing", unit="file")

    for audio_path in progress:
        try:
            entry = run_pipeline(audio_path, mode=LLM_MODE)
            save_log_entry(entry, all_logs)
            progress.set_postfix(
                status=entry["overall_status"],
                file=audio_path.stem[:20],
            )
        except Exception as e:
            logger.error(f"Unhandled error for {audio_path.name}: {e}")
            logger.error(traceback.format_exc())
            error_entry = {
                "filename": audio_path.name,
                "timestamp": datetime.now().isoformat(),
                "stages": {},
                "total_latency_ms": 0,
                "overall_status": "error",
                "unhandled_error": str(e),
            }
            save_log_entry(error_entry, all_logs)

    # Generate evaluation
    logger.info("Generating evaluation metrics...")
    eval_data = generate_evaluation(all_logs)
    print_summary(eval_data)

    logger.info("Pipeline execution complete!")
    logger.info(f"  Logs:       {LOG_FILE}")
    logger.info(f"  Audio out:  {OUTPUT_AUDIO_DIR}")
    logger.info(f"  Evaluation: {EVALUATION_FILE}")


if __name__ == "__main__":
    main()
