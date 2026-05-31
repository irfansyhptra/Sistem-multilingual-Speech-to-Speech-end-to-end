import os
import glob
import subprocess
import shutil
from pathlib import Path
from tqdm import tqdm

DATA_DIR = Path("Data")
BACKUP_DIR = Path("Data_backup")

# Ensure backup dir exists
BACKUP_DIR.mkdir(exist_ok=True)

# Find all wav files
wav_files = list(DATA_DIR.glob("*.wav"))
print(f"Found {len(wav_files)} files to normalize.")

# Add ffmpeg to path
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin" + os.pathsep + r"C:\Program Files\ffmpeg\bin" + os.pathsep + os.path.expanduser(r"~\AppData\Local\Microsoft\WinGet\Links")

success = 0
failed = 0

import shutil
ffmpeg_exe = r"C:\Users\LENOVO\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
import os
if not os.path.exists(ffmpeg_exe):
    print(f"Could not find ffmpeg at {ffmpeg_exe}.")
    exit(1)

for file_path in tqdm(wav_files, desc="Normalizing Audio"):
    backup_path = BACKUP_DIR / file_path.name
    temp_path = DATA_DIR / f"temp_{file_path.name}"
    
    # 1. Backup original file if not already backed up
    if not backup_path.exists():
        shutil.copy2(file_path, backup_path)
        
    # 2. Run ffmpeg to normalize: 16kHz, mono (1 channel), 16-bit PCM
    cmd = [
        ffmpeg_exe,
        "-y",               # Overwrite output
        "-i", str(file_path),
        "-ar", "16000",     # 16kHz sample rate (Whisper standard)
        "-ac", "1",         # Mono channel
        "-c:a", "pcm_s16le", # 16-bit PCM codec
        "-loglevel", "error",
        str(temp_path)
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        # Replace original with normalized file
        temp_path.replace(file_path)
        success += 1
    except subprocess.CalledProcessError as e:
        print(f"\nError normalizing {file_path.name}: {e.stderr.decode('utf-8', errors='ignore')}")
        if temp_path.exists():
            temp_path.unlink()
        failed += 1

print(f"\nNormalization complete! Success: {success}, Failed: {failed}")
print(f"Original files backed up in '{BACKUP_DIR}'")
