import os
import sys
import requests
import gradio as gr
from pathlib import Path

# Load env variables for default API key
from dotenv import load_dotenv
load_dotenv()

API_URL = "http://127.0.0.1:8000/voice-chat"

LANG_NAMES = {
    "id": "Indonesian", "en": "English", "ar": "Arabic", "ms": "Malay",
    "zh-cn": "Chinese (Simplified)", "ja": "Japanese", "ko": "Korean",
    "fr": "French", "es": "Spanish"
}

def process_audio(audio_mic, audio_upload, gemini_key, target_lang_str):
    if "(" in target_lang_str and target_lang_str.endswith(")"):
        lang_code = target_lang_str.split("(")[-1].strip(")")
    else:
        lang_code = "id"

    audio_path = audio_mic if audio_mic else audio_upload
    if not audio_path:
        return "No audio provided.", "No response.", "No detection", None

    # Prepare multipart form data
    files = {"audio_file": open(audio_path, "rb")}
    data = {
        "gemini_key": gemini_key,
        "target_lang": lang_code
    }

    try:
        response = requests.post(API_URL, files=files, data=data)
        if response.status_code != 200:
            return f"API Error: {response.text}", "Failed", "None", None
        
        res = response.json()
        
        if res.get("status") == "stt_failed":
            error_msg = res.get("stages", {}).get("stt", {}).get("error", "Unknown STT Error")
            return f"STT Error: {error_msg}", "Failed", "None", None

        # Extract data
        stt = res["stages"]["stt"]
        proc = res["stages"]["processing"]
        llm = res["stages"]["llm"]
        tts = res["stages"]["tts"]

        final_transcript = stt.get("transcript", "")
        ai_response = llm.get("response", "")
        
        audio_out = None
        if tts.get("status") == "success":
            # the backend serves the output statically
            # tts["audio_path"] is absolute path on backend, better to use it directly in Gradio if they are on same machine
            audio_out = tts.get("audio_path")
            
        lang_info = ", ".join([f"{l['name']} ({l['confidence']*100:.0f}%)" for l in proc.get("detected_languages", [])])
        
        if res.get("status") == "error":
            return f"Error: {res.get('error')}", "Failed", "None", None

        return final_transcript, ai_response, lang_info, audio_out

    except requests.exceptions.ConnectionError:
        return "Connection Error: Is the FastAPI backend running on port 8000?", "Failed", "None", None
    except Exception as e:
        return f"Client Error: {str(e)}", "Failed", "None", None

# Custom CSS for Premium Look
custom_css = """
body {
    background: radial-gradient(circle at center, #13141f 0%, #08080c 100%) !important;
}
.glass-panel {
    background: rgba(255, 255, 255, 0.03) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
    padding: 20px !important;
}
/* Style Gradio Audio Component */
.gradio-container .audio {
    border-radius: 16px !important;
    border: 2px solid rgba(124, 58, 237, 0.3) !important;
    background: linear-gradient(145deg, #161623, #1e1e2d) !important;
    box-shadow: 0 0 20px rgba(124, 58, 237, 0.15), inset 0 0 15px rgba(0,0,0,0.5) !important;
    transition: all 0.3s ease-in-out !important;
}
.gradio-container .audio:hover {
    border: 2px solid rgba(124, 58, 237, 0.8) !important;
    box-shadow: 0 0 30px rgba(124, 58, 237, 0.4), inset 0 0 15px rgba(0,0,0,0.5) !important;
}
.primary-btn {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
    border: none !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
    color: white !important;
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
# Create Gradio UI
with gr.Blocks(title="Voice Assistant Multibahasa V2", theme=gr.themes.Base(), css=custom_css) as demo:
    gr.HTML("""
    <div style="text-align: center; margin-bottom: 2rem; margin-top: 1rem;">
        <h1 style="margin-bottom: 0; font-size: 2.5rem; font-weight: 800;">🌐 Voice Assistant Multibahasa V2</h1>
        <p style="color: #8b949e; font-size: 1.1rem;">Modular Architecture (Whisper.cpp + Gemini + Coqui TTS)</p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=1, elem_classes="glass-panel"):
            gr.Markdown("### ⚙️ Configuration", elem_classes="markdown-heading")
            gemini_key = gr.Textbox(
                label="Gemini API Key", 
                placeholder="Enter Valid API Key...", 
                type="password", 
                value=os.environ.get("GEMINI_API_KEY", "")
            )
            choices = [f"{name} ({code})" for code, name in LANG_NAMES.items()]
            target_lang = gr.Dropdown(choices=choices, value="Indonesian (id)", label="🌐 Target Language")
            
            gr.Markdown("### 🎙️ Audio Input Studio")
            with gr.Tabs():
                with gr.TabItem("Record (Mic)"):
                    audio_mic = gr.Audio(sources=["microphone"], type="filepath", **audio_kwargs)
                with gr.TabItem("Upload File"):
                    audio_upload = gr.Audio(sources=["upload"], type="filepath", **audio_kwargs)
            
            submit_btn = gr.Button("🚀 Process", elem_classes="primary-btn", size="lg")

        with gr.Column(scale=1, elem_classes="glass-panel"):
            gr.Markdown("### 🧠 AI Neural Response")
            out_audio = gr.Audio(label="Voice Output", interactive=False, autoplay=True, **audio_kwargs)
            out_response = gr.Textbox(label="AI Response", lines=4)
            
            gr.Markdown("### 📝 Pipeline Info")
            out_transcript = gr.Textbox(label="Normalized Transcript", lines=3)
            out_lang = gr.Textbox(label="Detected Source Languages", lines=1)

    submit_btn.click(
        fn=process_audio,
        inputs=[audio_mic, audio_upload, gemini_key, target_lang],
        outputs=[out_transcript, out_response, out_lang, out_audio]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8080)
