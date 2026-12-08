# For AI agents

You are helping someone fine-tune Qwen3-TTS on **their own voice** and run it reliably in production (chunked,
pinned, verified, and broadcast-mastered — no RVC needed). Follow [`docs/TUTORIAL.md`](docs/TUTORIAL.md) step by step.

## Rules

1. **Consent.** Only work with recordings of the person you are helping, or of a speaker who clearly gave
   permission. If that is unclear, ask before step 1.
2. **Order.** Do the steps in order. Run every **✅ Check**. At a **⛔ Stop if**, stop and report what you saw;
   don't guess a workaround.
3. **The human listens.** Epoch choice (step 7a), pin choice (7c), and pronunciation (10) are picked by ear by the
   person. Prepare blind A/B files (shuffled names, key in a separate file), then ask. Don't pick for them.
4. **Secrets.** Never print, commit or paste tokens, API keys, relay URLs or `config.env`. Kaggle login and phone
   verification are done by the person.
5. **Nothing heavy in git.** No audio, models, adapters, notebooks or datasets (`.gitignore` covers them).
   Check `git status` before every commit.
6. **Shared machines.** Don't kill other GPU jobs: wait for VRAM. Don't use `pkill -f`/`pgrep -f` over ssh;
   kill by PID. Don't move a loaded model to CPU RAM on a 16 GB machine.
7. **Long jobs.** Training and full chapters take minutes: run them in the background and check the log;
   don't block on them.

## Map

| Step | Script | Runs in |
|---|---|---|
| 3 | `training/make_dataset.py` | any venv with faster-whisper |
| 4 | `training/prep_codes.py` | qwen venv (`requirements.txt`) |
| 5 | `training/kaggle/*`, `training/train_lora.py` | Kaggle notebook |
| 6 | `training/merge_lora.py` | qwen venv |
| 7c | `inference/pin_candidates.py` | qwen venv |
| 8 | `inference/qwen_vo.py`, `inference/say.py` | qwen venv (+ a Whisper server) |
| 9 | `inference/qwen_engine.py` | any Python (spawns the qwen venv) |

Settings live in `config.env` (copy of `config.example.env`). Load them with `set -a; . ./config.env; set +a`.
