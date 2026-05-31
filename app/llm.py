import os
import time
import json
from google import genai
from google.genai import types
from dotenv import load_dotenv
from .utils import logger, LANG_NAMES

load_dotenv()

def build_prompt(text: str, detected_langs: list, target_lang: str = "id") -> str:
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

def query_llm(text: str, detected_langs: list, api_key: str = "", target_lang: str = "id") -> dict:
    """Query Gemini LLM for a response."""
    result = {"status": "error", "prompt": "", "response": "",
              "latency_ms": 0, "error": None, "normalized_transcript": text}
    try:
        start = time.time()
        
        # Use provided key or fallback to env variable
        key = api_key if api_key else os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("API key not found. Please provide it via UI or .env file.")

        client = genai.Client(api_key=key)
        prompt = build_prompt(text, detected_langs, target_lang)
        result["prompt"] = prompt

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
            )
        )
        
        response_text = response.text.strip()
        # Clean markdown codeblocks if model hallucinated them
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
            
        try:
            parsed = json.loads(response_text)
            result["response"] = parsed.get("spoken_response", "")
            result["normalized_transcript"] = parsed.get("normalized_transcript", text)
        except json.JSONDecodeError:
            result["response"] = response_text
            
        result["latency_ms"] = round((time.time() - start) * 1000)
        result["status"] = "success"
    except Exception as e:
        logger.error(f"LLM failed: {e}")
        result["error"] = str(e)
        result["latency_ms"] = round((time.time() - start) * 1000)
        
    return result
