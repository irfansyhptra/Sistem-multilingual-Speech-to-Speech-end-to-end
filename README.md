# Voice Assistant Multibahasa V2

Sistem Voice Assistant Multibahasa berbasis pipeline Speech-to-Speech yang modular.

## Struktur Direktori

```text
voice-cs-system/ 
├── app/ 
│   ├── main.py       # FastAPI backend & pipeline logic
│   ├── stt.py        # Whisper.cpp integration
│   ├── llm.py        # Gemini API integration
│   ├── tts.py        # Coqui TTS integration
│   ├── utils.py      # Audio processing & normalizations
│   └── coqui_tts/    # (Local models) config.json, checkpoint_*.pth
├── log/              # Log aplikasi
├── data/ 
│   ├── corpus/       # Folder corpus (audio/transcripts)
│   └── manifests/ 
├── models/ 
│   └── whisper.cpp/  # Clone dari github.com/ggml-org/whisper.cpp
├── gradio_app/ 
│   └── app.py        # UI Gradio frontend
├── analisis_pipeline.py # Script pengujian otomatis corpus
├── README.md 
└── requirements.txt  
```

## Panduan Setup

### 1. Virtual Environment & Dependencies

```bash
# Buat dan aktifkan venv
python -m venv venv

# Windows
venv\Scripts\activate
# Linux/macOS
# source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install -U google-genai
```
*Note: Pastikan Python 3.9+ digunakan agar kompatibel dengan Google Gen AI SDK terbaru.*

### 2. Setup Whisper.cpp

```bash
cd models
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build
cmake --build build --config Release
```
Download model:
```bash
# Di dalam folder models/whisper.cpp/
./models/download-ggml-model.sh large-v3-turbo
# Atau sesuaikan ukuran model (base, small, medium) sesuai perangkat
```

### 3. Gemini API Key
Buat file `.env` di root proyek dan tambahkan API Key Anda:
```env
GEMINI_API_KEY=AIzaSyYourApiKeyHere
```
*JANGAN menaruh API key langsung di source code.*

### 4. Coqui TTS
Sistem ini menggunakan Coqui TTS (`TTS` package). Secara default, aplikasi akan mendownload model XTTS v2 otomatis.
Jika Anda memiliki model lokal, simpan asset di `app/coqui_tts/` (terdiri dari `checkpoint.pth` dan `config.json`). Sistem akan memprioritaskan model lokal tersebut. Uji sintesis secara manual jika diperlukan.

### 5. Menjalankan Sistem

Backend dan frontend telah dipisahkan, sehingga Anda harus menjalankan keduanya.

**1. Jalankan Backend (FastAPI)**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**2. Jalankan Frontend (Gradio)**
Buka terminal baru, aktifkan `venv` lagi, dan jalankan:
```bash
python gradio_app/app.py
```
Akses UI melalui browser di alamat yang diberikan oleh Gradio (biasanya `http://localhost:8080`).

---
Disusun oleh: Nurul Uzratun Nashriyyah, Willy Jonathan Arsyad
Program Studi Informatika Universitas Syiah Kuala
