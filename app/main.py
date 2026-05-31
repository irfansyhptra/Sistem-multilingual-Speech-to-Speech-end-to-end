import uuid
import time
import shutil
import traceback
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .utils import logger, DATA_DIR, process_text
from .stt import stt_transcribe
from .llm import query_llm
from .tts import text_to_speech, OUTPUT_DIR

app = FastAPI(title="Voice Assistant API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Mount outputs for TTS playback
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

@app.post("/voice-chat")
async def voice_chat(
    audio_file: UploadFile = File(...),
    gemini_key: str = Form(""),
    target_lang: str = Form("id"),
):
    """
    Main endpoint for the Voice Assistant pipeline.
    """
    request_id = str(uuid.uuid4())[:8]
    total_start = time.time()
    logger.info(f"[{request_id}] New voice-chat request received. Target lang: {target_lang}")

    # 1. Save uploaded file
    upload_path = UPLOAD_DIR / f"{request_id}_{audio_file.filename}"
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(audio_file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save audio: {e}")
        raise HTTPException(status_code=500, detail="Failed to save audio file")

    entry = {
        "id": request_id,
        "timestamp": datetime.now().isoformat(),
        "target_lang": target_lang,
        "stages": {},
        "status": "processing"
    }

    try:
        # Stage 1: STT
        logger.info(f"[{request_id}] Stage 1: STT (Whisper.cpp)")
        stt_result = stt_transcribe(str(upload_path))
        entry["stages"]["stt"] = stt_result

        if stt_result["status"] != "success":
            entry["status"] = "stt_failed"
            return JSONResponse(entry)

        # Stage 2: Text Processing
        logger.info(f"[{request_id}] Stage 2: Processing")
        proc_result = process_text(stt_result["transcript"])
        entry["stages"]["processing"] = proc_result

        # Stage 3: LLM
        logger.info(f"[{request_id}] Stage 3: LLM (Gemini)")
        llm_result = query_llm(
            proc_result["normalized_text"], 
            proc_result["detected_languages"], 
            api_key=gemini_key, 
            target_lang=target_lang
        )
        entry["stages"]["llm"] = llm_result
        
        # Overwrite STT transcript with normalized translation from LLM
        if llm_result.get("normalized_transcript"):
            entry["stages"]["stt"]["transcript"] = llm_result["normalized_transcript"]
            
        response_text = llm_result.get("response", proc_result["normalized_text"])

        # Stage 4: TTS
        logger.info(f"[{request_id}] Stage 4: TTS (Coqui)")
        tts_result = text_to_speech(response_text, target_lang, request_id)
        entry["stages"]["tts"] = tts_result

        all_ok = all(
            entry["stages"].get(s, {}).get("status") == "success"
            for s in ["stt", "processing", "llm", "tts"]
        )
        entry["status"] = "success" if all_ok else "partial"
        
    except Exception as e:
        entry["status"] = "error"
        entry["error"] = str(e)
        logger.error(f"[{request_id}] Pipeline error: {traceback.format_exc()}")
    finally:
        # Cleanup input audio
        upload_path.unlink(missing_ok=True)
        entry["total_latency_ms"] = round((time.time() - total_start) * 1000)

    logger.info(f"[{request_id}] Pipeline complete in {entry.get('total_latency_ms')}ms")
    return JSONResponse(entry)

@app.get("/health")
def health_check():
    return {"status": "ok", "version": "2.0"}
