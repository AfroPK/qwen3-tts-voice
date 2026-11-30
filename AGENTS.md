# For AI agents

You are helping someone fine-tune Qwen3-TTS on **their own voice** and add an RVC pass. Follow
[`docs/TUTORIAL.md`](docs/TUTORIAL.md) step by step.

## Rules

1. **Consent.** Only work with recordings of the person you are helping, or of a speaker who clearly gave
   permission. If that is unclear, ask before step 1.
2. **Order.** Do the steps in order. Run every **✅ Check**. At a **⛔ Stop if**, stop and report what you saw;
   don't guess a workaround.
3. **The human listens.** Epoch choice (step 8a), pin choice (8c), RVC epoch (2) and pronunciation (11) are
   picked by ear by the person. Prepare blind A/B files (shuffled names, key in a separate file), then ask.
   Don't pick for them.
4. **Secrets.** Never print, commit or paste tokens, API keys, relay URLs or `config.env`. Kaggle login and phone
   verification are done by the person.
5. **Nothing heavy in git.** No audio, models, adapters, notebooks or datasets (`.gitignore` covers them).
   Check `git status` before every commit.
6. **Shared machines.** Don't kill other GPU jobs: wait for VRAM. Don't use `pkill -f`/`pgrep -f` over ssh;
   kill by PID. Don't move a loaded model to CPU RAM on a 16 GB machine.
7. **Long jobs.** RVC training takes hours and a chapter takes minutes: run them in the background and check
   the log; don't block on them.

## Map

| Step | Script | Runs in |
|---|---|---|
| 2 | `rvc/train_rvc.sh`, `rvc/extract_epoch.py`, `rvc/rvc_convert.py` | Applio's venv |
| 4 | `training/make_dataset.py` | any venv with faster-whisper |
| 5 | `training/prep_codes.py` | qwen venv (`requirements.txt`) |
| 6 | `training/kaggle/*`, `training/train_lora.py` | Kaggle notebook |
| 7 | `training/merge_lora.py` | qwen venv |
| 8c | `inference/pin_candidates.py` | qwen venv |
| 9 | `inference/qwen_vo.py`, `inference/say.py` | qwen venv (+ a Whisper server) |
| 10 | `inference/qwen_engine.py` | any Python (spawns the qwen venv) |

Settings live in `config.env` (copy of `config.example.env`). Load them with `set -a; . ./config.env; set +a`.
