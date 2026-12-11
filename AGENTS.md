# For AI agents

You are helping someone fine-tune **Qwen3-TTS-12Hz-1.7B-CustomVoice** on **their own voice** with Emotion-Preserving LoRA + Acoustic-Anchored `v4` Continuation, native emotes (`[laugh]`, `[chuckle]`, `[sigh]`, `[whisper]`, `[gasp]`, `[scoff]`), and transparent SM7B mastering — no RVC needed. Follow [`docs/TUTORIAL.md`](docs/TUTORIAL.md) step by step.

## Rules

1. **Consent.** Only work with recordings of the person you are helping, or of a speaker who clearly gave permission.
2. **Dry studio audio only.** Never train on music-heavy YouTube clips even after `demucs`/`htdemucs` separation (residual synth/phasing bleeds into the LoRA). Use an isolated mic track (e.g. OBS Track 1).
3. **The human listens.** Epoch choice, studio anchor choice, and emote calibration are verified by ear. Always listen / present A/B samples before switching production pipelines.
4. **Secrets.** Never print, commit, or paste tokens, API keys, or `config.env`.
5. **Nothing heavy in git.** No audio, models, adapters, notebooks, or datasets (`.gitignore` covers them). Check `git status` before every commit.
6. **Shared 6 GB GPU etiquette.** Never kill other GPU jobs; wait for VRAM via `/tmp/qwen_voice.lock`. Run each Qwen generation round in a spawned child process so PyTorch/NVIDIA releases 100% of VRAM before Whisper runs. If Whisper uses systemd socket activation, pause `WHISPER_SOCKET` during Qwen rounds and always restore it in `finally:`.
7. **Emote cue hygiene.** Never pass literal `"Sigh..."` to Qwen (it speaks the word "sigh" aloud); use `"Hhh..."` + exhale instruct (handled automatically by `[sigh]` in `qwen_vo.py`). Always strip `[...]` tags before rendering subtitles or running Whisper QC.

## Map

| Step | Script | Runs in |
|---|---|---|
| 3 | `training/make_dataset.py` | any venv with faster-whisper |
| 4 | `training/make_anchors.py` | qwen venv (`requirements.txt`) — ECAPA norm-15 centroid + ~24% native emotion anchors + 12 Hz codes |
| 5 | `training/train_lora.py` | qwen venv (fits 6 GB local GPU in ~24 min, or Kaggle T4) |
| 6 | `training/merge_lora.py` | qwen venv — merges LoRA + speaker row 3000 into `CustomVoice` |
| 7 | `inference/say.py` | qwen venv — generate & audition candidate 10–15 s studio anchor (`QWEN_ANCHOR_WAV`) |
| 8 | `inference/qwen_vo.py` | qwen venv (+ OpenAI-compatible Whisper/CrispASR server) |
| 9 | `inference/qwen_engine.py` | any Python (spawns the qwen venv cleanly) |

Settings live in `config.env` (copy of `config.example.env`). Load them with `set -a; . ./config.env; set +a`.
