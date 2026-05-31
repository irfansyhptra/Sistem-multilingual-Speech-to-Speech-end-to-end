import time
import os
import subprocess
from pathlib import Path
from pydub import AudioSegment
from .utils import logger, MODELS_DIR, format_audio_for_whisper, LANG_NAMES

WHISPER_CPP_DIR = MODELS_DIR / "whisper.cpp"
WHISPER_MODEL = WHISPER_CPP_DIR / "models" / "ggml-large-v3-turbo.bin"

# Attempt to find whisper executable (can be main.exe or whisper-cli.exe)
WHISPER_EXEC = None
possible_exec_paths = [
    WHISPER_CPP_DIR / "build" / "bin" / "Release" / "whisper-cli.exe",
    WHISPER_CPP_DIR / "build" / "bin" / "Release" / "main.exe",
    WHISPER_CPP_DIR / "build" / "bin" / "whisper-cli",
    WHISPER_CPP_DIR / "build" / "bin" / "main",
    WHISPER_CPP_DIR / "main",
]
for p in possible_exec_paths:
    if p.exists():
        WHISPER_EXEC = p
        break

def stt_transcribe(audio_path: str) -> dict:
    """Transcribe audio using Whisper.cpp CLI."""
    result = {"status": "error", "transcript": "", "language": "id", "language_name": "Indonesian",
              "duration_seconds": 0.0, "latency_ms": 0, "error": None}
    
    start = time.time()
    try:
        audio = AudioSegment.from_file(audio_path)
        result["duration_seconds"] = round(len(audio) / 1000.0, 2)
        
        if not WHISPER_EXEC or not WHISPER_MODEL.exists():
            # Graceful error if user hasn't built whisper.cpp yet
            error_msg = "Whisper.cpp executable or model not found. Please follow README instructions to clone, build, and download the model."
            logger.error(error_msg)
            result["error"] = error_msg
            return result

        # Whisper.cpp requires 16kHz wav
        tmp_wav = Path(audio_path).with_suffix(".16k.wav")
        format_audio_for_whisper(audio_path, str(tmp_wav))

        # Build CLI command
        # -m model, -f file, -l auto (detect language), -otxt (output txt)
        cmd = [
            str(WHISPER_EXEC),
            "-m", str(WHISPER_MODEL),
            "-f", str(tmp_wav),
            "-l", "auto",
            "-nt" # no timestamps
        ]
        
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        # Parse stdout for transcript (whisper.cpp outputs transcript to stdout or file)
        # -nt flag outputs raw text without timestamps
        stdout_lines = process.stdout.strip().split("\n")
        transcript = ""
        language = "id" # default fallback
        
        for line in stdout_lines:
            if line.startswith("[") and "]" in line: continue # skip log lines
            transcript += line + " "
            
        # Parse stderr for language detection
        for line in process.stderr.split("\n"):
            if "auto-detected language:" in line:
                # Example: system_info: n_threads = 4 / 8 | ... auto-detected language: en (English)
                parts = line.split("auto-detected language:")[-1].strip()
                language = parts.split(" ")[0].strip() # get the code e.g., 'en'
                
        result["transcript"] = transcript.strip()
        result["language"] = language
        result["language_name"] = LANG_NAMES.get(language, language)
        
        # Cleanup
        tmp_wav.unlink(missing_ok=True)
        
        if not result["transcript"]:
            result["error"] = "Empty transcription from whisper.cpp"
            
        result["status"] = "success" if result["transcript"] else "error"
        
    except Exception as e:
        logger.error(f"STT failed: {e}")
        result["error"] = str(e)
        
    result["latency_ms"] = round((time.time() - start) * 1000)
    return result
