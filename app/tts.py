import time
import os
from pathlib import Path
from pydub import AudioSegment
from .utils import logger, LANG_MAP_TTS, COQUI_TTS_DIR, DATA_DIR

OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Coqui TTS globals
tts_engine = None
COQUI_MODEL_PATH = COQUI_TTS_DIR / "checkpoint.pth"
COQUI_CONFIG_PATH = COQUI_TTS_DIR / "config.json"
# We can use a default XTTS model if local files don't exist
# We use lazy loading for the TTS engine to not block startup if not needed immediately
def get_tts_engine():
    global tts_engine
    if tts_engine is None:
        try:
            from TTS.api import TTS
            os.environ["COQUI_TOS_AGREED"] = "1"
            
            # Check if local model exists
            if COQUI_MODEL_PATH.exists() and COQUI_CONFIG_PATH.exists():
                logger.info(f"Loading local Coqui TTS model from {COQUI_TTS_DIR}")
                tts_engine = TTS(model_path=str(COQUI_MODEL_PATH), config_path=str(COQUI_CONFIG_PATH), progress_bar=False, gpu=False)
            else:
                logger.info("Local Coqui TTS model not found. Downloading/using default xtts_v2...")
                tts_engine = TTS("tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False, gpu=False)
        except Exception as e:
            logger.error(f"Failed to initialize Coqui TTS: {e}")
            raise e
    return tts_engine

def text_to_speech(text: str, target_lang: str, output_id: str) -> dict:
    """Convert text to speech using Coqui TTS."""
    result = {"status": "error", "audio_url": "", "audio_path": "", "latency_ms": 0, "error": None}
    try:
        start = time.time()
        engine = get_tts_engine()

        lang = LANG_MAP_TTS.get(target_lang, "en") # XTTS supports en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, hu, ko, ja, hi
        
        # XTTS requires a speaker for voice cloning. We'll use a default one.
        # If the user has a custom speaker file, they can modify this.
        speaker_name = "Ana Florence" # Default XTTS speaker
        
        wav_path = OUTPUT_DIR / f"{output_id}_response.wav"
        
        # Synthesize
        engine.tts_to_file(text=text, file_path=str(wav_path), speaker=speaker_name, language=lang)

        result["audio_path"] = str(wav_path)
        result["audio_url"] = f"/outputs/{output_id}_response.wav"
        result["latency_ms"] = round((time.time() - start) * 1000)
        result["status"] = "success"
    except Exception as e:
        logger.error(f"TTS failed: {e}")
        result["error"] = str(e)
    return result
