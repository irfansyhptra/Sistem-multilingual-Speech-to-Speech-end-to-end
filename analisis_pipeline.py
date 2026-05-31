import os
import glob
import time
import json
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_URL = "http://127.0.0.1:8000/voice-chat"
BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "data" / "corpus" / "audio"
RESULTS_FILE = BASE_DIR / "data" / "analysis_results.json"

def run_analysis():
    print("="*50)
    print(" PIPELINE ANALISIS KESELURUHAN CORPUS AUDIO")
    print("="*50)
    
    if not CORPUS_DIR.exists():
        print(f"[!] Folder corpus tidak ditemukan: {CORPUS_DIR}")
        print("[!] Silakan buat folder tersebut dan masukkan file WAV/MP3 Anda.")
        return

    audio_files = []
    for ext in ["*.wav", "*.mp3", "*.ogg", "*.flac"]:
        audio_files.extend(CORPUS_DIR.glob(ext))
        
    if not audio_files:
        print(f"[!] Tidak ada file audio di {CORPUS_DIR}")
        return
        
    print(f"Menemukan {len(audio_files)} file audio. Memulai pengujian...")
    
    results = []
    
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    
    for i, file_path in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] Memproses: {file_path.name}")
        
        try:
            with open(file_path, "rb") as f:
                files = {"audio_file": f}
                data = {"gemini_key": gemini_key, "target_lang": "id"}
                
                start = time.time()
                response = requests.post(API_URL, files=files, data=data)
                
                if response.status_code == 200:
                    res_json = response.json()
                    res_json["file_name"] = file_path.name
                    results.append(res_json)
                    print(f"   => Success. Latency: {res_json.get('total_latency_ms')}ms")
                else:
                    print(f"   => Error API: HTTP {response.status_code}")
                    results.append({"file_name": file_path.name, "status": "api_error", "details": response.text})
                    
        except Exception as e:
            print(f"   => Error Client: {e}")
            results.append({"file_name": file_path.name, "status": "client_error", "details": str(e)})
            
    # Save results
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print("\n" + "="*50)
    print(f"Analisis selesai! Hasil disimpan ke: {RESULTS_FILE}")
    print("="*50)

if __name__ == "__main__":
    run_analysis()
