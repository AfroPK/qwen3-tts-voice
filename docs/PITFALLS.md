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
- Fix: respell the word in the spoken text only. Some words ("tortoise" in pinned mode) don't respond to
  respelling; best-of-3 re-reads cover them.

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
