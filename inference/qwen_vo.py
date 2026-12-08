"""Step 8: read text in YOUR fine-tuned voice without cut-offs, every chunk sounding like the same recording.

    python qwen_vo.py in.json out/ --model models/myvoice-ep12-base --ref ref/pin.wav --ref-text ref/pin.txt

in.json = [{"id": "ch01", "text": "...", "must": {"spoken": ["heard_form"]}}, ...]
  -> out/<id>.wav per item + out/report.json (+ out/chunks/)

Why each part exists (details in docs/JOURNEY.md and docs/PITFALLS.md):
- CHUNKS: the fine-tune only ever saw 2-14 s clips, so it learned to stop early on long text (a 173-word chapter
  ended after 12 s). Text is read in sentence-aligned chunks of <= 30 words (~11 s) and joined with 0.18 s pauses.
- PINNING & SAMPLING: read one chunk at a time and each one picks a different "room" from the training data (mic,
  reverb, level). Every chunk is read in voice-clone (ICL) mode against ONE fixed reference clip of the fine-tuned
  voice with speaker-locked sampling (0.72 / 0.88 / 0.70) so timbre stays consistent across seeds. This needs the
  merged weights loaded with the BASE config (voice clone is a Base-model mode).
- LENGTH & CUT-OFF CHECK: a chunk shorter than 0.6x or longer than 1.8x of expected duration, OR still ringing above
  -45 dBFS in its final 20 ms (stopped mid-word), is re-read with a new seed. Clean takes get a gentle tail release
  (50 ms cosine fade + 0.16 s silence if sound touches the last 40 ms) and a strict post-silence click guard.
- WORD CHECK: Whisper transcribes every chunk; dropped words (including proper nouns), badly mismatched proper nouns
  (especially at chunk ends), wrong non-name words, and missed `must` pronunciations trigger re-reads in rounds of 3
  takes (up to 3 rounds). Numbers, decimals, and common units (km, km², %, °C, etc.) are normalized before diffing.
- LEVELING & MASTERING: every chunk is active-speech RMS leveled to -20 dBFS before stitching so consecutive sentences
  never jump in volume. The stitched track gets an optional SM7B-style broadcast vocal chain (QWEN_MASTER=1) using
  two-step LINEAR ebur128 LUFS gain (-16 LUFS) + true-peak limiter (never 1-pass dynamic loudnorm AGC, which pumps
  quiet trailing clicks, and never silenceremove, which shaves soft word endings).
- GPU SHARING: Qwen (fp16, ~4.5 GB while generating) and Whisper don't fit on a 6 GB card together. If you set
  WHISPER_SERVICE (a systemd unit), Whisper is stopped while Qwen generates and started for the checks; the idle
  model (~3.7 GB) stays loaded beside it. One reader at a time (file lock), and it waits for VRAM, never kills.

Env: WHISPER_URL (asr.py), WHISPER_SERVICE (optional systemd unit, needs passwordless `sudo -n systemctl`),
     QWEN_VOICE_LOCK (default /tmp/qwen_voice.lock), QWEN_NEED_MB (default 4600),
     QWEN_TEMP (0.72), QWEN_TOP_P (0.88), QWEN_SUB_TEMP (0.70), QWEN_REP_PEN (1.05), QWEN_MASTER (1).
"""
import argparse, difflib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MAX_WORDS, WPM, GAP_S, TRIES, ROUNDS = 30, 165, 0.18, 5, 3
LO, HI = 0.60, 1.80          # allowed duration / expected duration
SLACK = 1.2                  # extra seconds allowed on top (short lines: breaths and pauses dominate)
CPS = 14.0                   # letters per second, for lines with long or made-up words
SIM = 0.70                   # a mismatched span passes if heard and script spell this alike (ASR noise)
TAKES = 3                    # takes per re-read round
SMALL = {"the", "a", "an", "his", "her", "their", "its", "and", "of", "to", "in", "on", "that", "this"}

# Mid-word cut-off and tail-release thresholds
CLIP_DB, CLIP_WIN = -45.0, 0.02
TAIL_THR, TAIL_WIN, FADE_S, PAD_S = 0.004, 0.04, 0.05, 0.16

# Speaker-locked decoding + broadcast mastering defaults (env-overridable)
GEN_TEMP = float(os.environ.get("QWEN_TEMP", "0.72"))
GEN_TOP_P = float(os.environ.get("QWEN_TOP_P", "0.88"))
GEN_SUB_TEMP = float(os.environ.get("QWEN_SUB_TEMP", "0.70"))
GEN_REP_PEN = float(os.environ.get("QWEN_REP_PEN", "1.05"))
MASTER_ON = os.environ.get("QWEN_MASTER", "1") != "0"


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


def trim(w, sr, thr=0.004, pad=0.16):     # gentle: never shave a soft last word
    import numpy as np
    idx = np.where(np.abs(w) > thr)[0]
    if not len(idx): return w
    return w[max(0, idx[0] - int(pad * sr)): min(len(w), idx[-1] + int(pad * sr))]


def declick_tail(w, sr):
    """Strip an isolated trailing codec pop (<= 20 ms burst below -30 dBFS occurring AFTER >= 80 ms of dead
    silence <= -55 dBFS in the final 0.45 s). Strict silence requirement ensures stop-consonant closures
    (10-45 ms before /b,p,t,d,k,g/ or final sibilants) are NEVER mistaken for clicks."""
    import numpy as np
    x = np.asarray(w, dtype=np.float32)
    win = int(0.010 * sr)  # 10 ms frames
    if len(x) < int(0.50 * sr) or win < 1:
        return x
    mono = x.mean(1) if x.ndim > 1 else x
    n_tail = min(len(mono), int(0.45 * sr))
    start_off = len(mono) - n_tail
    nb = n_tail // win
    bins = np.array([
        20.0 * np.log10(np.sqrt(np.mean(mono[start_off + k * win: start_off + (k + 1) * win].astype(np.float64) ** 2)) + 1e-9)
        for k in range(nb)
    ])
    active = np.where(bins > -50.0)[0]
    if not len(active):
        return x
    end_idx = int(active[-1])
    i = end_idx
    while i >= 0 and bins[i] > -50.0:
        i -= 1
    island_len = end_idx - i          # in 10 ms frames
    island_peak_db = float(bins[i + 1: end_idx + 1].max())
    valley_len = 0
    j = i
    while j >= 0 and bins[j] <= -55.0:
        valley_len += 1
        j -= 1
    if island_len <= 2 and island_peak_db < -30.0 and valley_len >= 8 and j >= 0 and bins[:j + 1].max() > -30.0:
        cut = start_off + (i + 1) * win
        y = x[:cut].copy()
        f = min(len(y), int(0.020 * sr))
        ramp = (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, f))).astype(np.float32)
        y[-f:] *= ramp if y.ndim == 1 else ramp[:, None]
        pad = np.zeros((int(PAD_S * sr),) + y.shape[1:], np.float32)
        return np.concatenate([y, pad])
    return x


def clipped(w, sr):
    """True when a take ends MID-SOUND: the model stopped while the last word was still ringing.
    A clean take decays to near-silence within trim()'s 0.16 s tail pad."""
    import numpy as np
    n = int(CLIP_WIN * sr)
    if len(w) <= n: return False
    x = np.asarray(w[-n:], dtype=np.float64)
    x = x.mean(1) if x.ndim > 1 else x
    return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9) > CLIP_DB


def release(w, sr):
    """A take whose sound still runs into its last 40 ms (quiet tail, or a cut no re-read could fix) gets a
    50 ms cosine fade-out and 0.16 s of silence, so the last word releases instead of stopping dead."""
    import numpy as np
    w = np.asarray(w, dtype=np.float32)
    n = int(TAIL_WIN * sr)
    w = declick_tail(w, sr)
    if len(w) <= n or np.abs(w[-n:]).max() <= TAIL_THR:
        return w
    f = min(len(w), int(FADE_S * sr))
    ramp = (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, f))).astype(np.float32)
    w = w.copy()
    w[-f:] *= ramp if w.ndim == 1 else ramp[:, None]
    pad = np.zeros((int(PAD_S * sr),) + w.shape[1:], np.float32)
    return np.concatenate([w, pad])


def match_level(w, target_db=-20.0, max_gain_db=6.0):
    """Normalize active-speech RMS of a chunk to `target_db` (clamped +-max_gain_db) so consecutive sentences
    never jump in volume. Soft-limits peaks at -1.5 dBFS before mastering."""
    import numpy as np
    x = np.asarray(w, dtype=np.float32)
    if not len(x):
        return x
    mono = x.mean(1) if x.ndim > 1 else x
    active = mono[np.abs(mono) > 0.008]
    if len(active) < 400:
        return x
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)) + 1e-9)
    cur_db = 20.0 * np.log10(rms)
    gain_db = max(-max_gain_db, min(max_gain_db, target_db - cur_db))
    y = x * float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(y)))
    ceil = float(10.0 ** (-1.5 / 20.0))
    if peak > ceil:
        y = y * (ceil / peak)
    return y.astype(np.float32)


def master_voice(wav_path: Path, sr: int = 24000) -> None:
    """Apply a warm SM7B-style broadcast vocal chain with LINEAR ebur128 LUFS gain (no 1-pass loudnorm AGC
    pumping that lifts quiet trailing breaths/clicks, and no silenceremove that shaves soft endings)."""
    if not MASTER_ON:
        return
    wav_path = Path(wav_path)
    eq_tmp = wav_path.with_name(wav_path.stem + ".eq.wav")
    tmp = wav_path.with_name(wav_path.stem + ".master.wav")
    eq_af = (
        "afftdn=nr=8:nf=-32:tn=1,"
        "highpass=f=80,"
        "equalizer=f=180:t=q:w=1.1:g=1.5,"
        "equalizer=f=2800:t=q:w=1.2:g=1.2,"
        "equalizer=f=6500:t=q:w=1.5:g=-1.5,"
        "acompressor=threshold=-18dB:ratio=1.8:attack=15:release=160:makeup=1.0,"
        "apad=pad_dur=0.18"
    )
    try:
        r1 = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
             "-af", eq_af, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(eq_tmp)],
            capture_output=True, text=True, timeout=120)
        if r1.returncode != 0 or not eq_tmp.exists():
            return
        r_m = subprocess.run(
            ["ffmpeg", "-hide_banner", "-nostats", "-i", str(eq_tmp), "-af", "ebur128", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        vals = re.findall(r"I:\s+(-?[\d.]+)\s+LUFS", r_m.stderr)
        gain_db = 0.0
        if vals:
            lufs = float(vals[-1])
            if lufs > -60.0:
                gain_db = max(-8.0, min(8.0, -16.0 - lufs))
        lim_af = f"volume={gain_db:+.2f}dB,alimiter=limit=0.84:attack=5:release=50:level=disabled"
        r2 = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(eq_tmp),
             "-af", lim_af, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)],
            capture_output=True, text=True, timeout=120)
        if r2.returncode == 0 and tmp.exists() and tmp.stat().st_size > 2000:
            tmp.replace(wav_path)
    except Exception:
        pass
    finally:
        eq_tmp.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def n2w(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size and n < size * 1000:
            return n2w(n // size) + " " + name + ("" if n % size == 0 else " " + n2w(n % size))
    return " ".join(ONES[int(d)] for d in str(n))


# Units Whisper writes as symbols or abbreviations next to a number
UNITS = [
    (r"(?:km²|km2|sq\.?\s*km)\b", "square kilometres"),
    (r"(?:mi²|mi2|sq\.?\s*mi)\b", "square miles"),
    (r"GB\b", "gigabytes"), (r"TB\b", "terabytes"),
    (r"km/s\b", "kilometres per second"), (r"km/h\b", "kilometres per hour"), (r"mph\b", "miles per hour"),
    (r"km\b", "kilometres"), (r"kg\b", "kilograms"),
    (r"°\s*C\b", "degrees celsius"), (r"°\s*F\b", "degrees fahrenheit"),
    (r"°", "degrees"), (r"%", "percent"),
]


def _num(m):
    whole, frac = re.sub(r"[,\s]", "", m.group(1)), m.group(2)
    out = n2w(int(whole))
    if frac:
        out += " point " + " ".join(ONES[int(d)] for d in frac)
    return " " + out + " "


def words(t):
    t = t.replace("’", "'")
    t = re.sub(r"(\d)\s?bn\b", r"\1 billion", t, flags=re.I)
    for pat, rep in UNITS:
        t = re.sub(r"(?<=[\d\s])" + pat, " " + rep, t)
    t = re.sub(r"(\d{1,3}(?:[,\u00a0\u202f ]\d{3})+(?!\d)|\d+)(?:\.(\d+))?", _num, t)
    t = re.sub(r"[^A-Za-z' -]+", " ", t).replace("-", "")
    return [w.strip("'").lower() for w in t.split() if w.strip("'")]


def name_set(text):
    """Respelled names (hyphenated) and capitalised words that don't start a sentence."""
    names = {w.replace("-", "").lower() for w in re.findall(r"\b\w+(?:-\w+)+\b", text)}
    for m in re.finditer(r"(?<![.!?]\s)\b([A-Z][a-z]+)", text.strip()):
        if m.start() > 0: names.add(m.group(1).lower())
    return names


def word_check(script, heard, must=None):
    """-> (ok, problems). Fails on dropped words (including proper nouns), badly mismatched proper nouns
    (stricter on the final word of a chunk to catch cut-off names), wrong non-name words, and missed `must` forms."""
    s, h, names = words(script), words(heard), name_set(script)
    probs = []
    flat = re.sub(r"[^a-z]", "", heard.lower())
    for spoken, forms in (must or {}).items():
        if spoken.lower() in script.lower() and not any(f in flat for f in forms):
            probs.append(f"'{spoken}' heard '{heard}'")
    for op, a, b, c, d in difflib.SequenceMatcher(None, s, h, autojunk=False).get_opcodes():
        if op in ("equal", "insert"): continue
        sim = difflib.SequenceMatcher(None, "".join(s[a:b]), "".join(h[c:d])).ratio()
        if not [w for w in s[a:b] if w not in names]:
            # Never skip a completely dropped name (op == "delete") or a severely mangled/cut-off final name
            min_name_sim = 0.65 if b == len(s) else 0.55
            if op != "delete" and sim >= min_name_sim:
                continue
        if b - a == 1 and d - c <= 1 and s[a] in SMALL and (d == c or h[c] in SMALL): continue   # "the" -> "a"
        if sim >= SIM: continue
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
    musts = {it["id"]: it.get("must") or {} for it in items}
    state = {key: {"text": c, "tries": 0, "len_rereads": 0, "word_rereads": 0, "ok": False, "probs": []} for key, c in todo.items()}
    from asr import asr
    m = prompt = lock = None
    pending = list(todo)
    try:
        for rnd in range(ROUNDS + 1):
            if not pending: break
            def _have(k):   # resume: reuse a chunk only if it was read from the same text and didn't clip mid-word
                w, t = cdir / f"{k[0]}_c{k[1]:02d}.wav", cdir / f"{k[0]}_c{k[1]:02d}.txt"
                if not (w.exists() and t.exists() and t.read_text() == todo[k]): return False
                x, r = sf.read(w, dtype="float32")
                return not clipped(x, r)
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
                                                       max_new_tokens=int(exp * 12.5 * 2.5) + 60,
                                                       temperature=GEN_TEMP, top_p=GEN_TOP_P,
                                                       subtalker_temperature=GEN_SUB_TEMP, subtalker_top_p=GEN_TOP_P,
                                                       repetition_penalty=GEN_REP_PEN)
                        w = trim(np.asarray(w[0], dtype=np.float32), sr); d = len(w) / sr
                        inr, clip = LO * exp <= d <= HI * exp + SLACK, clipped(w, sr)
                        rank = (not inr, clip, abs(d - exp))   # in range, then clean ending, then closest length
                        if closest is None or rank < closest[2]: closest = (w, d, rank)
                        if inr and not clip: break
                        if clip and inr:
                            st["clip_rereads"] = st.get("clip_rereads", 0) + 1
                            print(f"  {key[0]} chunk {key[1]}: ends mid-word -> re-read", flush=True)
                            continue
                        st["len_rereads"] += 1
                        print(f"  {key[0]} chunk {key[1]}: {d:.1f}s for {n} words (expected {exp:.1f}s) -> re-read", flush=True)
                    else:
                        w = closest[0]   # every try out of range: keep the best-ranked take
                    f = base if rnd == 0 else base.with_name(f"{base.stem}_t{j}.wav")
                    sf.write(f, release(w, sr), sr); cands[key].append(f)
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
                    heard = asr(f); ok, probs = word_check(todo[key], heard, musts[key[0]])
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
            parts += [match_level(w), np.zeros(int(GAP_S * sr), np.float32)]   # already released at save time; level-match only
        dst = out / f"{it['id']}.wav"
        sf.write(dst, np.concatenate(parts[:-1]), sr)
        master_voice(dst, sr)
    rep = [{"id": k[0], "chunk": k[1], **v} for k, v in state.items()]
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    bad = [r for r in rep if not r["ok"]]
    print(f"DONE chunks {len(rep)} | length re-reads {sum(r['len_rereads'] for r in rep)} | word re-reads "
          f"{sum(r['word_rereads'] for r in rep)} | still flagged {len(bad)}", flush=True)
    for r in bad:
        print("  FLAGGED", r["id"], r["chunk"], r["probs"], "| heard:", r.get("heard"), flush=True)


if __name__ == "__main__":
    main()
