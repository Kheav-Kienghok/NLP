import os
import torchaudio
import torchaudio.functional as F
from transformers import pipeline
import soundfile as sf
import tempfile

# ---------------------------
# 1. Create a safe download directory
# ---------------------------
ROOT = "./data/librispeech"
os.makedirs(ROOT, exist_ok=True)

# ---------------------------
# 2. Load test-clean split
# ---------------------------
dataset = torchaudio.datasets.LIBRISPEECH(
    root=ROOT,
    url="test-clean",
    download=True
)

# ---------------------------
# 3. Load Whisper ASR (CPU)
# ---------------------------
asr_whisper = pipeline("automatic-speech-recognition", model="openai/whisper-tiny", device=-1)

# ---------------------------
# 4. Run inference on sample 0
# ---------------------------
waveform, sr, transcript, *_ = dataset[0]

# Convert to mono
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

# Resample to 16 kHz
if sr != 16000:
    waveform = F.resample(waveform, orig_freq=sr, new_freq=16000)
    sr = 16000

# Save to temp WAV
with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
    sf.write(tmp.name, waveform.squeeze().numpy(), sr)
    prediction = asr_whisper(tmp.name)["text"]

print("REFERENCE :", transcript)
print("PREDICTION:", prediction)
