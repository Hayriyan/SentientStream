# SentientStream

SentientStream is a multimodal affective AI pipeline: synchronized speech audio and facial video enter separate deep learning encoders, meet inside a cross-attention fusion layer, and produce an emotional state prediction with a compact text reasoning summary.

## Architecture

![SentientStream model architecture](assets/model_architecture.svg)

```text
raw video clip ──► face detection + crop ──► ResNet frame encoder ──► Transformer temporal tokens ┐
                                                                                                   │
                                                                                       Cross-Attention Fusion
                                                                                                   │
raw speech audio ─► waveform normalize ─► Mel-spectrogram ─► CNN + BiGRU audio tokens ─────────────┘
                                                                                                   │
                                                                         emotion logits + reasoning summary
```

## What This Shows

- **Multimodal fusion:** 5D video tensors and 4D audio spectrogram batches are encoded independently, then aligned with bidirectional cross-attention.
- **Architectural diversity:** the audio branch uses CNN feature extraction plus a BiGRU; the vision branch uses a ResNet frame encoder plus Transformer temporal modeling.
- **Custom training:** the training loop uses native PyTorch, mixed precision, gradient clipping, focal loss, and a warmup cosine learning-rate schedule.
- **Deployment path:** a FastAPI endpoint accepts audio and video uploads, and the exporter can turn trained checkpoints into ONNX.

## Repository Layout

```text
sentient-stream/
├── data/                 # Audio/video preprocessing and CSV dataset loading
├── models/               # Audio, vision, and cross-attention fusion architectures
├── training/             # Focal loss, warmup cosine scheduler, custom training loop
├── deployment/           # FastAPI app, ONNX export, Dockerfile
├── scripts/              # Dataset manifest utilities
├── tests/                # Shape-level smoke tests
└── README.md
```

## Mathematical Notes

For class imbalance, SentientStream uses focal loss:

```math
FL(p_t) = -\alpha_t(1 - p_t)^\gamma \log(p_t)
```

The factor `(1 - p_t)^gamma` down-weights easy majority-class samples and keeps gradient pressure on rare emotions such as fear or disgust.

Fusion uses bidirectional cross-attention. Visual tokens query audio tokens, and audio tokens query visual tokens:

```math
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

The final embedding combines visual context, audio context, their absolute difference, and their elementwise product before classification.

## Dataset Format

Use RAVDESS, IEMOCAP, or a custom synchronized dataset. Training expects a CSV manifest:

```csv
video_path,audio_path,label
/datasets/ravdess/happy/clip_001.mp4,/datasets/ravdess/happy/clip_001.wav,2
```

For folder-per-emotion datasets where paired `.mp4` and `.wav` files share a basename:

```bash
python scripts/make_manifest.py --root datasets/ravdess --output datasets/train_manifest.csv
```

For official RAVDESS video speech downloads, first extract the `Video_Speech_Actor_XX.zip`
files into a raw folder, then run:

```bash
python scripts/prepare_ravdess.py \
  --raw-root datasets/ravdess_raw \
  --output-root datasets/ravdess \
  --manifest datasets/manifest.csv
```

This parses the RAVDESS filename emotion codes, creates emotion folders, extracts `.wav`
audio from each audio-video `.mp4`, and writes `datasets/train_manifest.csv` plus
`datasets/val_manifest.csv`.

## Train

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m training.train \
  --train-manifest datasets/train_manifest.csv \
  --val-manifest datasets/val_manifest.csv \
  --num-classes 8 \
  --epochs 20 \
  --batch-size 4
```

Best checkpoints are written to `checkpoints/best.pt`.

## Train on Modal GPU

After `modal setup` is complete and your token is active, install the Modal client locally:

```bash
pip install modal
```

Put your dataset in a folder like:

```text
datasets/ravdess/happy/clip_001.mp4
datasets/ravdess/happy/clip_001.wav
datasets/ravdess/sad/clip_002.mp4
datasets/ravdess/sad/clip_002.wav
```

Upload the dataset, create train/validation manifests, and train on an A10G GPU:

```bash
modal run modal_train.py --action all \
  --local-dir datasets \
  --dataset-root /vol/datasets/ravdess \
  --num-classes 8 \
  --epochs 20 \
  --batch-size 4
```

For separate steps:

```bash
modal run modal_train.py --action upload --local-dir datasets
modal run modal_train.py --action prepare --dataset-root /vol/datasets/ravdess
modal run modal_train.py --action train --epochs 20 --batch-size 4
```

The best checkpoint is saved inside the Modal Volume at `/vol/checkpoints/best.pt`.

Download it locally with:

```bash
modal volume get sentient-stream-volume /checkpoints/best.pt checkpoints/best.pt
```

## Run the API

```bash
uvicorn deployment.app:app --reload --host 0.0.0.0 --port 8000
```

Then post paired media files:

```bash
curl -X POST http://localhost:8000/predict \
  -F "video=@sample.mp4" \
  -F "audio=@sample.wav"
```

## Docker

```bash
docker build -f deployment/Dockerfile -t sentient-stream .
docker run --rm -p 8000:8000 sentient-stream
```

## Export

```bash
python deployment/export_onnx.py --checkpoint checkpoints/best.pt --output deployment/sentient_stream.onnx
```

## Performance Reporting

Recommended experiment artifacts to add after the first training run:

- `assets/logs/loss_curve.png`
- `assets/logs/confusion_matrix.png`
- TensorBoard or Weights & Biases dashboard link
- Per-class precision, recall, and F1 for the target dataset

These artifacts make the repository read like a finished deep learning project instead of a model dump.
