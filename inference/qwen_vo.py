"""Step 8: read text in YOUR fine-tuned voice without cut-offs, every chunk sounding like the same recording.

    python qwen_vo.py in.json out/ --model models/myvoice-ep12-base --ref ref/pin.wav --ref-text ref/pin.txt

in.json = [{"id": "ch01", "text": "..."}, ...]  ->  out/<id>.wav per item + out/report.json (+ out/chunks/)

Why each part exists (details in docs/JOURNEY.md):
- CHUNKS: the fine-tune only ever saw 2-14 s clips, so it learned to stop early on long text (a 173-word chapter
  ended after 12 s). Text is read in sentence-aligned chunks of <= 30 words (~11 s) and joined with 0.3 s pauses.
- PINNING: read one chunk at a time and each one picks a different "room" from the training data (mic, reverb,
  level). Every chunk is read in voice-clone (ICL) mode against ONE fixed reference clip of the fine-tuned voice, so
  they all match it. This needs the merged weights loaded with the BASE config (voice clone is a Base-model mode).
- LENGTH CHECK: a chunk shorter than 0.6x or longer than 1.8x of (words / 165 wpm) is re-read with a new seed.
- WORD CHECK: Whisper transcribes every chunk; a span that was clearly not said (not a name, not a number written as
  digits, not "the"->"a", not an ASR spelling like "Ekbenian") fails it. Failed chunks are re-read in rounds of 3
  takes; the first passing take wins. Up to 3 rounds; a chunk that never passes is reported (caller falls back).
- GPU SHARING: Qwen (fp16, ~4.5 GB while generating) and Whisper don't fit on a 6 GB card together. If you set
  WHISPER_SERVICE (a systemd unit), Whisper is stopped while Qwen generates and started for the checks; the idle
  model (~3.7 GB) stays loaded beside it. One reader at a time (file lock), and it waits for VRAM, never kills.

Env: WHISPER_URL (asr.py), WHISPER_SERVICE (optional systemd unit, needs passwordless `sudo -n systemctl`),
     QWEN_VOICE_LOCK (default /tmp/qwen_voice.lock), QWEN_NEED_MB (default 4600).
"""
import argparse, difflib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAX_WORDS, WPM, GAP_S, TRIES, ROUNDS = 30, 165, 0.30, 5, 3
LO, HI = 0.60, 1.80          # allowed duration / expected duration
SLACK = 1.2                  # extra seconds allowed on top (short lines: breaths and pauses dominate)
CPS = 14.0                   # letters per second, for lines with long or made-up words
SIM = 0.70                   # a mismatched span passes if heard and script spell this alike (ASR noise)
TAKES = 3                    # takes per re-read round
SMALL = {"the", "a", "an", "his", "her", "their", "its", "and", "of", "to", "in", "on", "that", "this"}


def chunks(text, max_words=MAX_WORDS):
    sents = re.split(r"(?<=[.!?…])[\"”’)]?\s+", text.strip())
    out, cur = [], ""
    for s in sents:
        parts = [s]
        if len(s.split()) > max_words:
            parts, buf = [], ""
            for p in re.split(r"(?<=[,;:—])\s+", s):
                if buf and len((buf + " " + p).split()) > max_words: parts.append(buf); buf = p
                else: buf = (buf + " " + p).strip()
            if buf: parts.append(buf)
            parts = [" ".join(p.split()[i:i + max_words]) for p in parts for i in range(0, len(p.split()), max_words)]
        for p in parts:
            if cur and len((cur + " " + p).split()) > max_words: out.append(cur); cur = p
            else: cur = (cur + " " + p).strip()
    if cur: out.append(cur)
    return out


def expected_secs(text):
    """Speaking time from words (165 wpm) or letters (14/s), whichever is longer."""
    return max(len(text.split()) / WPM * 60, len(re.sub(r"[^A-Za-z]", "", text)) / CPS)


def trim(w, sr, thr=0.004, pad=0.12):     # gentle: never shave a soft last word
    import numpy as np
    idx = np.where(np.abs(w) > thr)[0]
    if not len(idx): return w
    return w[max(0, idx[0] - int(pad * sr)): min(len(w), idx[-1] + int(pad * sr))]


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def n2w(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    if n < 10000 and n % 1000 == 0: return ONES[n // 1000] + " thousand"
    return str(n)


def words(t):
    t = re.sub(r"\d+", lambda m: n2w(int(m.group())), t.replace("’", "'"))
    t = re.sub(r"[^A-Za-z' -]+", " ", t).replace("-", "")
    return [w.strip("'").lower() for w in t.split() if w.strip("'")]


def name_set(text):
    """Respelled names (hyphenated) and capitalised words that don't start a sentence."""
    names = {w.replace("-", "").lower() for w in re.findall(r"\b\w+(?:-\w+)+\b", text)}
    for m in re.finditer(r"(?<![.!?]\s)\b([A-Z][a-z]+)", text.strip()):
        if m.start() > 0: names.add(m.group(1).lower())
    return names


def word_check(script, heard):
    """-> (ok, problems). Fails on a script span ASR heard as something clearly different (not a name, not ASR spelling)."""
    s, h, names = words(script), words(heard), name_set(script)
    probs = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, s, h, autojunk=False).get_opcodes():
        if op in ("equal", "insert"): continue
        if not [w for w in s[a:b] if w not in names]: continue
        if b - a == 1 and d - c <= 1 and s[a] in SMALL and (d == c or h[c] in SMALL): continue   # "the" -> "a"
        if difflib.SequenceMatcher(None, "".join(s[a:b]), "".join(h[c:d])).ratio() >= SIM: continue
        probs.append(f"'{' '.join(s[a:b])}' heard '{' '.join(h[c:d])}'")
    return (not probs), probs


def whisper(on):
    """Stop/start the Whisper service around generation (only if WHISPER_SERVICE is set)."""
    svc = os.environ.get("WHISPER_SERVICE")
    if not svc:
        return
    subprocess.run(["sudo", "-n", "systemctl", "start" if on else "stop", svc], check=False)
    if on:
        import urllib.request
        base = os.environ.get("WHISPER_URL", "http://127.0.0.1:8020").rstrip("/")
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/health", timeout=3); return
            except Exception:
                time.sleep(2)


LOCK = os.environ.get("QWEN_VOICE_LOCK", "/tmp/qwen_voice.lock")


def gpu_lock():
    """One Qwen reader at a time across all channels (it stops whisper, which the others' checks need)."""
    import fcntl
    f = open(LOCK, "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
        except OSError:
            if time.time() - t0 > 3600: raise RuntimeError("qwen voice lock busy for 60 min")
            time.sleep(10)


def wait_vram(need_mb=int(os.environ.get("QWEN_NEED_MB", 4600)), minutes=20):
    """Qwen fp16 peaks ~4.5 GB on the 6 GB card: wait for other GPU users (never kill them)."""
    t0 = time.time()
    while True:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            free = int(r.stdout.split()[0])
        except Exception:
            return
        if free >= need_mb: return
        if time.time() - t0 > minutes * 60:
            raise RuntimeError(f"GPU busy: {free} MB free, Qwen needs {need_mb} MB")
        print(f"  [qwen] waiting for GPU room ({free} MB free)", flush=True); time.sleep(20)


def main():
    import numpy as np, soundfile as sf, torch
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--model", required=True, help="merged weights with the BASE config (voice-clone mode)")
    ap.add_argument("--ref", required=True, help="pinned reference clip, 6-12 s, of the fine-tuned voice")
    ap.add_argument("--ref-text", required=True, help="exact transcript of --ref (a .txt file)")
    ap.add_argument("--language", default="English")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true", help="keep chunk wavs already on disk; check them first")
    a = ap.parse_args()
    out = Path(a.out); cdir = out / "chunks"; cdir.mkdir(parents=True, exist_ok=True)
    items = [i for i in json.load(open(a.inp)) if not a.ids or i["id"] in a.ids]
    todo = {(it["id"], k): c for it in items for k, c in enumerate(chunks(it["text"]))}
    state = {key: {"text": c, "tries": 0, "len_rereads": 0, "word_rereads": 0, "ok": False, "probs": []} for key, c in todo.items()}
    from asr import asr
    m = prompt = lock = None
    pending = list(todo)
    try:
        for rnd in range(ROUNDS + 1):
            if not pending: break
            def _have(k):   # resume: reuse a chunk only if it was read from the same text
                w, t = cdir / f"{k[0]}_c{k[1]:02d}.wav", cdir / f"{k[0]}_c{k[1]:02d}.txt"
                return w.exists() and t.exists() and t.read_text() == todo[k]
            gen = [k for k in pending if not (a.resume and rnd == 0 and _have(k))]
            t0 = time.time()
            if gen:
                if lock is None: lock = gpu_lock()
                whisper(False)
                if m is None:   # load once; idle it holds ~3.7 GB and whisper (~1.1 GB) fits beside it for the checks
                    wait_vram()
                    from qwen_tts import Qwen3TTSModel
                    m = Qwen3TTSModel.from_pretrained(a.model, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
                    prompt = m.create_voice_clone_prompt(ref_audio=a.ref, ref_text=Path(a.ref_text).read_text().strip(),
                                                         x_vector_only_mode=False)
            cands = {}
            for key in gen:
                st, c = state[key], todo[key]; n = len(c.split()); exp = expected_secs(c)
                base = cdir / f"{key[0]}_c{key[1]:02d}.wav"
                cands[key] = []
                for j in range(1 if rnd == 0 else TAKES):      # re-reads: several takes, the check keeps the best
                    closest = None
                    for tr in range(TRIES):
                        torch.manual_seed(7 + 1000 * st["tries"] + key[1]); st["tries"] += 1
                        w, sr = m.generate_voice_clone(text=c, language=a.language, voice_clone_prompt=prompt,
                                                       max_new_tokens=int(exp * 12.5 * 2.5) + 60)
                        w = trim(np.asarray(w[0], dtype=np.float32), sr); d = len(w) / sr
                        if closest is None or abs(d - exp) < abs(closest[1] - exp): closest = (w, d)
                        if LO * exp <= d <= HI * exp + SLACK: break
                        st["len_rereads"] += 1
                        print(f"  {key[0]} chunk {key[1]}: {d:.1f}s for {n} words (expected {exp:.1f}s) -> re-read", flush=True)
                    else:
                        w = closest[0]   # every try out of range: keep the one closest to the expected length
                    f = base if rnd == 0 else base.with_name(f"{base.stem}_t{j}.wav")
                    sf.write(f, w, sr); cands[key].append(f)
                (cdir / f"{key[0]}_c{key[1]:02d}.txt").write_text(c)
            print(f"round {rnd}: read {sum(len(v) for v in cands.values())} takes in {time.time()-t0:.0f}s", flush=True)
            # model stays on the GPU (moving it to RAM while whisper loads OOM-killed a 16 GB RAM box);
            # free only the generation scratch so whisper fits
            torch.cuda.empty_cache()
            whisper(True)
            nxt = []
            for key in pending:
                base = cdir / f"{key[0]}_c{key[1]:02d}.wav"
                best = None
                for f in cands.get(key, [base]):
                    heard = asr(f); ok, probs = word_check(todo[key], heard)
                    if best is None or (ok, -len(probs)) > (best[1], -len(best[2])): best = (f, ok, probs, heard)
                    if ok: break
                f, ok, probs, heard = best
                if f != base: shutil.copyfile(f, base)
                for c in cands.get(key, []):
                    if c != base: c.unlink(missing_ok=True)
                state[key].update(ok=ok, probs=probs, heard=heard)
                if not ok:
                    print(f"  {key[0]} chunk {key[1]}: {'; '.join(probs)}", flush=True)
                    if rnd < ROUNDS: state[key]["word_rereads"] += 1; nxt.append(key)
            pending = nxt
    finally:
        whisper(True)
    for it in items:
        parts, sr = [], 24000
        for k in sorted(k for k in todo if k[0] == it["id"]):
            w, sr = sf.read(cdir / f"{k[0]}_c{k[1]:02d}.wav", dtype="float32")
            parts += [w, np.zeros(int(GAP_S * sr), np.float32)]
        sf.write(out / f"{it['id']}.wav", np.concatenate(parts[:-1]), sr)
    rep = [{"id": k[0], "chunk": k[1], **v} for k, v in state.items()]
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    bad = [r for r in rep if not r["ok"]]
    print(f"DONE chunks {len(rep)} | length re-reads {sum(r['len_rereads'] for r in rep)} | word re-reads "
          f"{sum(r['word_rereads'] for r in rep)} | still flagged {len(bad)}", flush=True)
    for r in bad:
        print("  FLAGGED", r["id"], r["chunk"], r["probs"], "| heard:", r.get("heard"), flush=True)


if __name__ == "__main__":
    main()
