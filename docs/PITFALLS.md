# Pitfalls

Every one of these happened during this project. Each entry says what you see, why it happens and what to do.

## Training

**First talker loss around 10 instead of around 1.2**
- Cause: the official fine-tune script shifts the labels, and the model shifts them again inside its loss.
  The model learns to predict two steps ahead and the output is babble.
- Fix: use `training/train_lora.py`, which passes unshifted labels.

**CUDA out of memory on a T4**
- Cause: batch 4 in fp32.
- Fix: batch 1 with grad-accum 8 (same effective batch). The T4 has no bf16, so fp16 training is unstable for
  this model; stay in fp32.

**Merged model sounds like the base voice**
- Cause: some LoRA pairs were not merged, because PEFT key names differ from the model's.
- Fix: `merge_lora.py` prints `merged N LoRA pairs` and stops if any adapter key has no target. Expect 231
  for r16 on attention + MLP.

**Merged model can't make audio**
- Cause: `speech_tokenizer/` (the codec) was not copied into the merged folder.
- Fix: `merge_lora.py` copies it. Check that `speech_tokenizer/model.safetensors` exists.

**Later epochs stop speaking after ~12 s**
- Cause: every training clip was under 14 s.
- Fix: read in chunks of at most 30 words (`qwen_vo.py`). If it is still bad, pick an earlier epoch.

## Kaggle

**Notebook can't download the bundle (404)**
- Cause: a named Cloudflare tunnel's config on the same machine handled the quick tunnel's requests.
- Fix: `tunnel.sh` runs `cloudflared` with an empty `--config`.

**GPU hours run out**
- Cause: the session keeps running after training ends.
- Fix: stop the session as soon as the adapters are saved. Kaggle's weekly GPU quota is limited.

**Secrets**
- The relay URL contains a random token. Make a new one each run and don't post the notebook with it.
  `.gitignore` blocks `*.ipynb` and `.relay_token`.

## Inference

**Chunks sound like different rooms**
- Cause: each chunk generated in custom-voice mode picks its own recording conditions from the training data.
- Fix: voice-clone mode with one pinned clip (`ref/pin.wav` + exact `ref/pin.txt`).

**`tts_model_type` error or a refusal in voice-clone mode**
- Cause: the merged folder has the custom_voice config.
- Fix: make the Base-config folder (tutorial step 8b) and point `QWEN_MODEL` at it.

**Pinned read changes words near the start of every chunk**
- Cause: `pin.txt` doesn't match what `pin.wav` actually says.
- Fix: correct `pin.txt` by hand, word for word.

**Short lines always fail the length check**
- Cause: the word-count estimate is too short for short lines.
- Fix: the estimate is now max(words at 165 wpm, letters at 14/s) plus 1.2 s of slack, and the closest take is
  kept if no take passes.

**The same word fails every re-read**
- Cause: a pronunciation problem, not bad luck.
- Fix: respell the word in the spoken text only, and pass `"must": {"spoken": ["accepted_form"]}` in `in.json` if
  you want Whisper to verify the respelled word strictly. Some words ("tortoise" in pinned mode) don't respond to
  respelling; best-of-3 re-reads cover them.

**Chunks end mid-word even when length check passes**
- Cause: Qwen occasionally stops while the last word is still ringing (e.g. a 12-word line ending at 4.1 s still fits
  the length window).
- Fix: `clipped()` checks whether the final 20 ms is still above `-45 dBFS` and triggers a re-read; `release()` fades
  any remaining tail (`50 ms` cosine fade + `0.16 s` silence) so no chunk stops dead.

**Occasional line sounds like a deeper / slightly different voice**
- Cause: high sampling randomness (`temperature >= 0.82`) can drift speaker timbre on unlucky seeds.
- Fix: speaker-locked sampling defaults (`QWEN_TEMP=0.72`, `QWEN_TOP_P=0.88`, `QWEN_SUB_TEMP=0.70`, `QWEN_REP_PEN=1.05`).

**Trailing mouth-click / codec pop gets loud after loudness normalization**
- Cause: ffmpeg's 1-pass `loudnorm` uses dynamic AGC that pumps up quiet trailing breaths or codec pops at the end of
  a clip, and `silenceremove` inside mastering stacks with downstream silence gates to clip soft word tails.
- Fix: `master_voice()` measures integrated loudness with `ebur128`, applies a fixed LINEAR `volume` gain to `-16 LUFS`
  plus `alimiter=limit=0.84:level=disabled`, and never runs `silenceremove`.

**De-clicker chops off final syllables (e.g. "Calabar" → "Ca-") or final `-s`/`-z` consonants**
- Cause: a loose silence threshold (10–30 ms gap) mistakes normal stop-consonant closures before `/b, p, t, d, k, g/`
  and soft declarative endings for trailing clicks.
- Fix: `declick_tail()` requires at least `80 ms` of dead silence (`<= -55 dBFS`) before a `<= 20 ms` burst below
  `-30 dBFS`, and `release()` runs once at chunk save time (not twice during stitch).

**A cut-off or dropped proper noun silently passes `word_check()`**
- Cause: skipping all capitalized words (`name_set`) waves through dropped names or truncated final words (e.g.
  `"Calabar"` cut to `"Ca-"` and transcribed by Whisper as `"Canada"`).
- Fix: `word_check()` never skips deletions (`op == "delete"`), and replaced proper nouns still require `>= 0.55`
  similarity (`>= 0.65` on the final word of a chunk).

**Units and large numbers ("300,000 km", "km²", "4.2bn") fail `word_check()` on clean audio**
- Cause: Whisper transcribes spoken `"three hundred thousand kilometres"` as `"300,000 km"` or `"4.2 billion"` as `"4.2bn"`.
- Fix: `words()` expands thousands/millions/billions/trillions, decimals (`0.69` → `zero point six nine`), and common
  unit abbreviations (`km`, `km²`, `mi²`, `km/s`, `km/h`, `mph`, `kg`, `GB`, `TB`, `°C`, `°F`, `%`) before diffing.

## Shared GPU and server

**The whole server is OOM-killed**
- Cause: the model was moved to CPU RAM while Whisper loaded, on a 16 GB box.
- Fix: never park the model in RAM. Keep it on the GPU and run Whisper beside it.

**The reader waits for VRAM forever**
- Cause: it waited for 4.6 GB free while its own model still held ~3.7 GB.
- Fix: wait for VRAM only before the first load. Load once and keep the model.

**Whisper returns 500 errors**
- Cause: RVC or another job was using the GPU at the same time.
- Fix: one GPU job at a time (`QWEN_VOICE_LOCK`). RVC falls back to CPU when less than 1.8 GB is free.

**Whisper left stopped after a crash**
- Cause: the reader stops Whisper while generating.
- Fix: `qwen_engine.read` starts it again on timeout or failure. Check with `systemctl status`.

**Your ssh session dies when you stop a job**
- Cause: `pkill -f` or `pgrep -f` over ssh matches the ssh command line itself.
- Fix: find PIDs in a script file on the server and kill by PID.

## RVC (Applio)

**No per-epoch small models**
- Cause: Applio's `--save-every-weights` flag turns the feature off when passed (it is a toggle that is on by default).
- Fix: `train_rvc.sh` doesn't pass it, and `extract_epoch.py` can export any saved checkpoint.

**Slurred words**
- Cause: index rate 0.75.
- Fix: 0.5, with protect 0.33 and rmvpe.
