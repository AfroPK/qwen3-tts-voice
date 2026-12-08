# Tutorial: your own voice with Qwen3-TTS

From your own recordings to a broadcast-ready narrator that sounds like you: reads whole chapters without stopping
early, keeps one consistent sound across every chunk, checks its own words and re-reads its mistakes, and finishes
with a linear `-16 LUFS` studio vocal chain (no RVC required).

Every step has a **✅ Check** (what you should see) and a **⛔ Stop if** (what means something is wrong).
If you are an AI agent following this: do the steps in order, run every check, and stop and report at any
⛔ instead of improvising. Read [`AGENTS.md`](../AGENTS.md) first.

> [!IMPORTANT]
> Only clone **your own** voice, or a voice whose owner gave you clear permission. Never commit recordings,
> models, adapters or keys: `.gitignore` already blocks them.

---

## 0. What you need

| | Minimum | What I used |
|---|---|---|
| GPU for inference | NVIDIA, 6 GB VRAM | GTX 1060 6 GB (Pascal: no bf16, no int8_float16) |
| GPU for training | a free Kaggle T4 (16 GB) | Kaggle "GPU T4 x2", one GPU used |
| RAM | 16 GB | 16 GB (see the OOM pitfall in step 8) |
| Disk | ~15 GB | Base model 4.3 GB + one merged model 4.3 GB |
| OS | Linux (Windows works for training-data steps) | Ubuntu, Python 3.12 |
| Accounts | Kaggle (phone-verified, for GPU) | |
| Tools | ffmpeg, git, a Whisper server (step 8) | faster-whisper-server, large-v3-turbo |

Time: recording 1-2 h, Qwen LoRA training ~20 min on Kaggle, epoch + pin testing ~1 h.

---

## 1. Record your voice

- **15-30 minutes** of only your voice: no music, no other speakers, no heavy reverb. I used ~21 minutes
  from my old tutorial videos plus one fresh recording.
- Speak the way you want the narrator to speak (pace and energy carry over).
- Put the files in one folder, e.g. `recordings/` (wav, mp3, m4a or flac).
- Cut one **clean 8-12 s clip** as `my_ref.wav`. It feeds the speaker encoder during training.

✅ Check: `ffprobe` shows each file plays; you can't hear anyone else on them.
⛔ Stop if: there is background music under your voice — Qwen will learn it.

---

## 2. Set up the Qwen venv and download the Base model

```bash
python3.12 -m venv ~/qwen-venv && . ~/qwen-venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir models/Qwen3-TTS-12Hz-1.7B-Base
```

✅ Check: `python -c "import qwen_tts, peft, torch; print(torch.cuda.is_available())"` prints `True`.
Warnings about SoX and flash-attn are harmless.

---

## 3. Build the dataset

```bash
python training/make_dataset.py --src recordings/ --ref my_ref.wav --out data/
```

It transcribes with Whisper (word timestamps), cuts **2-14 s** sentence-sized clips at pauses, drops clips with
an odd speaking rate or too little level, and writes `data/train.jsonl`, `data/wavs/`, `data/ref.wav`.

✅ Check: the last lines show `minutes kept` (I kept **158 clips / 12 min** out of 21 min) and the sample texts
are punctuated sentences.
⛔ Stop if: fewer than ~80 clips, or texts have no punctuation (set `--prompt` to a sentence in your style).

---

## 4. Turn clips into speech codes

```bash
python training/prep_codes.py --base models/Qwen3-TTS-12Hz-1.7B-Base --data data/
```

✅ Check: `158 rows; first clip: N frames x 16 codebooks` (12.5 frames per second of audio).

---

## 5. Train the LoRA on Kaggle

Bundle what the notebook needs:

```bash
mkdir bundle && cp training/train_lora.py training/dataset.py bundle/
mkdir bundle/data && cp -r data/train_with_codes.jsonl data/wavs data/ref.wav bundle/data/
tar czf bundle.tar.gz -C bundle .
```

**Option A (simplest):** upload `bundle.tar.gz` as a **private** Kaggle Dataset, then
```bash
python training/kaggle/build_notebook.py --dataset /kaggle/input/<dataset-slug>/bundle.tar.gz --out train.ipynb
```
**Option B (what I used, files come back by themselves):** serve it from your machine.
```bash
TOK=$(python -c "import secrets; print(secrets.token_urlsafe(24))")
python training/kaggle/relay.py $TOK . &            # serves ./bundle.tar.gz, saves uploads to ./kaggle_out/
./training/kaggle/tunnel.sh $TOK                    # prints RELAY URL: https://....trycloudflare.com/<token>
python training/kaggle/build_notebook.py --relay <RELAY URL> --out train.ipynb
```

On kaggle.com: New Notebook → File → Import → `train.ipynb` → Settings: **Accelerator GPU T4 x2**,
**Internet on** → Run All. Stop the session when it finishes (GPU hours are limited per week).

What it does: LoRA rank 16 / alpha 32 on the talker's attention + MLP (19.2 M trainable params), fp32 base,
batch 1 x grad-accum 8, lr 1e-4 cosine, 15 epochs, saving every 3. About **73 s per epoch, ~11 GB peak**.

✅ Check the log:
- first lines: `talker` loss around **1.2**, total around **7.4**; after 15 epochs total around **4.6**;
- `saved lora_ep3.safetensors ...` every 3 epochs, plus `speaker.safetensors` once.

⛔ Stop if: the first `talker` loss is around **10**. That is the double-shift bug of the official script (it
trains the model to predict 2 steps ahead). `train_lora.py` fixes it; make sure you are running this one.
⛔ Stop if: CUDA out of memory: keep `--batch 1` (batch 4 does not fit in fp32 on a T4).

Download the adapters (Option A: notebook Output tab; Option B: they are already in `kaggle_out/`), then stop
the relay and tunnel: `kill %1; kill $(cat /tmp/cf_relay.pid)`.

---

## 6. Merge every saved epoch

```bash
for e in 3 6 9 12 15; do
  python training/merge_lora.py kaggle_out/lora_ep$e.safetensors models/myvoice-ep$e \
         --base models/Qwen3-TTS-12Hz-1.7B-Base --speaker myvoice
done
```

Each folder is a full model with your voice as the speaker `myvoice` (`generate_custom_voice`).
Merging takes about 30 s and 4.3 GB of disk per epoch, so delete the losers after step 7.

✅ Check: `merged 231 LoRA pairs (scale 2.0)`, and `models/myvoice-ep12/speech_tokenizer/model.safetensors` exists.

---

## 7. Pick the epoch, then the pin

**7a. Epoch: blind A/B.** Read the same ~170-word passage with each epoch, shuffle the names (`A.wav`, `B.wav`,
`C.wav`...), and keep the key in a separate file. Listen without knowing which is which.

```python
import torch
from qwen_tts import Qwen3TTSModel
m = Qwen3TTSModel.from_pretrained("models/myvoice-ep12", device_map="cuda:0", dtype=torch.float16)
w, sr = m.generate_custom_voice(text=passage, speaker="myvoice", language="English", max_new_tokens=2048)
```

What I found: **ep12** sounded closest to me. **ep15 stopped after 12 s** on a 173-word passage because the model
overfit to clip length (~14 s), which is why step 8 reads in short chunks.

**7b. Make a Base-config copy of the winner** (voice-clone mode is a Base-model feature):

```bash
mkdir models/myvoice-ep12-base && cd models/myvoice-ep12-base
for f in ../myvoice-ep12/*; do [ "$(basename $f)" = config.json ] || ln -s "$f" .; done
cp ../Qwen3-TTS-12Hz-1.7B-Base/config.json . && cd -
```

**7c. Pin candidates.** Read one chunk at a time and each chunk picks a different "room" from the training data
(mic, reverb, level): joined, it sounds like different rooms. The fix is to read every chunk against **one
fixed clip of the fine-tuned voice**. Make candidates and pick one (or pick two: e.g. a calm `story_pin` for
long-form chapters and an energetic `ranking_pin` for Shorts):

```bash
python inference/pin_candidates.py --model models/myvoice-ep12 --speaker myvoice --out pins/
# listen to pins/pin_N.wav; pick the one with the energy you want everywhere
mkdir -p ref && cp pins/pin_3.wav ref/pin.wav && cp pins/pin_3.txt ref/pin.txt
```

✅ Check: `ref/pin.txt` is the **exact** words of `ref/pin.wav` (fix it by hand if the take changed a word).

---

## 8. Read text without cut-offs (broadcast-mastered)

```bash
cp config.example.env config.env      # fill in QWEN_*, WHISPER_URL
set -a; . ./config.env; set +a
python inference/say.py "Long ago, in a village by the river, there lived a clever tortoise." out.wav
```

For whole chapters, give `qwen_vo.py` a list:

```bash
echo '[{"id": "ch01", "text": "...the whole chapter..."}]' > in.json
$QWEN_PY inference/qwen_vo.py in.json out/ --model $QWEN_MODEL --ref $QWEN_REF --ref-text $QWEN_REF_TEXT
```

What happens (every stage exists because something went wrong without it; see [JOURNEY](JOURNEY.md) and
[PITFALLS](PITFALLS.md)):

1. **Chunks** of at most 30 words, cut at sentence ends (then commas), joined with `0.18 s` pauses.
2. **Pinned + speaker-locked sampling**: every chunk is generated in voice-clone mode against `ref/pin.wav` with
   tightened sampling (`temperature=0.72`, `top_p=0.88`, `subtalker_temperature=0.70`, `repetition_penalty=1.05`) so
   timbre never drifts across seeds.
3. **Length & mid-word cut-off check**: a chunk outside `0.6x`–`(1.8x + 1.2 s)` of expected length, or still ringing
   above `-45 dBFS` in its final `20 ms`, is re-read with a new seed (up to 5 tries). Clean takes get a gentle tail
   release (`50 ms` cosine fade + `0.16 s` silence if sound touches the last `40 ms`) and a strict post-silence
   de-clicker (`>= 80 ms` silence before a `<= 20 ms` pop, so stop-consonant syllables are never clipped).
4. **Word check**: Whisper transcribes each chunk. Dropped words (including proper nouns), badly mismatched proper
   nouns (`< 0.55` similarity, or `< 0.65` on the final word of a chunk), wrong non-name words, and missed `must`
   pronunciations trigger re-reads (3 takes per round, up to 3 rounds). Numbers up to trillions, decimals, and common
   units (`km`, `km²`, `km/s`, `°C`, `GB`, `%`) are normalized before diffing.
5. **Leveling & broadcast mastering**: every chunk's active-speech RMS is leveled to `-20 dBFS` before stitching. Then
   `master_voice()` (`QWEN_MASTER=1`) runs an SM7B-style vocal chain (`afftdn`, `highpass=80`, subtle warmth/presence/
   de-ess EQ, light `1.8:1` compression) followed by **two-step linear `ebur128` LUFS gain to `-16 LUFS`** and a
   true-peak limiter (`alimiter=0.84`) — no 1-pass dynamic `loudnorm` pumping and no `silenceremove`.
6. **GPU sharing**: with `WHISPER_SERVICE` set, Whisper is stopped while Qwen generates and started for the
   checks (Qwen ~4.5 GB while generating, ~3.7 GB idle, Whisper ~1.1 GB, card 6 GB).

✅ Check: the last line, e.g. `DONE chunks 72 | length re-reads 0 | word re-reads 5 | still flagged 0`.
⛔ Stop if: the same word fails every round. It's a pronunciation problem, not bad luck: see step 10.

---

## 9. Plug it into a pipeline

```python
import shutil, sys
sys.path.insert(0, "/path/to/qwen3-tts-voice/inference")
import qwen_engine

if qwen_engine.enabled():
    got = qwen_engine.read(
        [{"id": "ch01", "text": ch1}, {"id": "ch02", "text": ch2}],
        work_dir,
        timeout=budget_s,
        pin="story",          # uses ref/story_pin.wav + .txt (omit for QWEN_REF)
        accept_flawed=True,   # keep Qwen's best take if a stubborn word stayed flagged
    )
    for cid, wav in got.items():
        if wav:
            shutil.copyfile(wav, final[cid])
```

Because `qwen_vo.py` already levels every chunk and masters the output to `-16 LUFS`, no downstream RVC pass is
needed.

Rules that matter in a shared box:
- **One reader at a time** (file lock). It stops Whisper, which other jobs may need.
- **Wait for VRAM, never kill** other GPU users.
- **Time budget + resume**: on timeout the reader is stopped and finished chunks stay on disk; the next run with
  `--resume` (`qwen_engine` always passes it) reuses chunks whose text did not change and didn't clip mid-word.
- Speed on a GTX 1060: a ~170-word chapter takes ~2.5 min to read, ~5-7 min including checks and re-reads.

---

## 10. Pronunciation of names and made-up words

The voice reads what you give it. For names and invented words, give it a spelling that sounds right only in
the text sent to the TTS (keep the real spelling in captions and titles), and pass `"must"` so Whisper enforces it:

```python
PRONOUNCE = {"Adet": "Ah-det", "Memeclopedia": "Meem-clo-peedia"}
MUST = {"Meem-clo-peedia": ["memeclopedia", "memeklopedia"]}
for written, spoken in PRONOUNCE.items():
    text = re.sub(rf"\b{re.escape(written)}\b", spoken, text)
# pass {"id": "vo_01", "text": text, "must": MUST} to qwen_engine.read()
```

Test 2-3 spellings with `say.py` and pick by ear. Respelling does **not** fix every word: "tortoise" came out
as something Whisper heard as "daughters" about half the time in pinned mode, whatever the spelling. The
best-of-3 re-reads handle that.

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Speech stops after ~12 s on long text | fine-tune learned short clips | read in chunks (step 8); try an earlier epoch |
| Word cuts off mid-syllable at chunk end | Qwen stopped mid-sound | `clipped()` + `release()` in `qwen_vo.py` (fixed) |
| One sentence sounds deeper / different voice | sampling temp too loose | speaker-locked `0.72 / 0.88 / 0.70` defaults (fixed) |
| Loud trailing click after normalization | 1-pass `loudnorm` AGC pumping | linear `ebur128` gain + `alimiter=0.84` (fixed) |
| Final syllable (e.g. `-bar`, `-s`) chopped | aggressive de-clicker or `silenceremove` | `declick_tail` requires `>= 80 ms` silence; no `silenceremove` |
| Cut-off proper noun passes check | all capitalized words skipped | `word_check` rejects dropped or `< 0.65` final names (fixed) |
| Chunks sound like different rooms | each chunk picks its own "room" | pin one reference (step 7c) |
| First talker loss ~10 | double-shifted labels in the official script | use `training/train_lora.py` |
| Merged model can't decode audio | `speech_tokenizer/model.safetensors` not copied | use this `merge_lora.py` |
| `tts_model_type` error in voice clone | custom_voice config | use the Base-config copy (step 7b) |
| Reader waits for VRAM forever | waiting on its own loaded model | load once, keep it on the GPU (fixed in `qwen_vo.py`) |
| Box OOM-killed between rounds | model moved to RAM while Whisper loads | keep it on the GPU (fixed) |
| Units/numbers fail word check (`300,000 km`) | Whisper writes digits/symbols | `words()` expands units & numbers up to trillions (fixed) |
| Kaggle can't fetch the bundle (404) | named-tunnel ingress catches the quick tunnel | `tunnel.sh` uses an empty `--config` |
| Your ssh session dies when stopping things | `pkill -f`/`pgrep -f` matched the ssh command | kill by PID from a script file |

More in [PITFALLS.md](PITFALLS.md).
