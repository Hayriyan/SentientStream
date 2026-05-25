from __future__ import annotations

import tempfile
import os
from pathlib import Path

import torch
from fastapi import FastAPI, File, UploadFile

from data.preprocess import AudioPreprocessor, VideoPreprocessor
from models.fusion_net import EmotionLabeler, MultimodalFusionNet

LABELS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

app = FastAPI(title="SentientStream", version="0.1.0")
audio_preprocessor = AudioPreprocessor()
video_preprocessor = VideoPreprocessor()
labeler = EmotionLabeler(LABELS)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MultimodalFusionNet(num_classes=len(LABELS)).to(device).eval()
checkpoint_path = os.getenv("SENTIENTSTREAM_CHECKPOINT")
if checkpoint_path:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "device": device}


@app.post("/predict")
async def predict(
    video: UploadFile = File(...),
    audio: UploadFile = File(...),
) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / (video.filename or "clip.mp4")
        audio_path = Path(tmpdir) / (audio.filename or "speech.wav")
        video_path.write_bytes(await video.read())
        audio_path.write_bytes(await audio.read())

        frames = video_preprocessor(video_path).unsqueeze(0).to(device)
        mel = audio_preprocessor(audio_path).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(frames=frames, mel_spectrogram=mel)
    return labeler.summarize(logits)[0]
