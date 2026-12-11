"""Step 8: Emotion-Preserving CustomVoice + Acoustic-Anchored v4 Continuation reader.

    python inference/qwen_vo.py in.json out/ \
      --model models/myvoice-cv-v1 --speaker myvoice --style documentary \
      --anchor-wav ref/studio_anchor.wav --anchor-txt ref/studio_anchor.txt

in.json = [{"id": "ch01", "text": "...", "style"?: str, "instruct"?: str, "must"?: {"spoken": ["heard"]}}, ...]
  -> out/<id>.wav per item + out/report.json (+ out/chunks/)

Why each layer exists (see docs/JOURNEY.md and docs/PITFALLS.md):
- ACOUSTIC-ANCHORED CONTINUATION (v4): untagged narration chunks condition on ONE fixed 10-15 s studio anchor
  (`ref_code` + trained speaker row 3000 + `instruct_ids`, decoded together with `speech_tokenizer.decode` and sliced
  cleanly) at calm studio sampling (0.80 / 0.92 / 0.75). Every chunk from 0:00 to 15:00 locks to the exact same mic
  distance, chest warmth, and cadence — zero "two different recordings" seams. Ranking/hype Shorts dynamically anchor
  to their first clean untagged line so all countdown lines share one session.
- UNCONSTRAINED NATIVE EMOTES: explicit inline tags ([laugh], [chuckle], [sigh], [whisper], [gasp], [scoff],
  [excited], [solemn], [warm]) drop the anchor and run pure CustomVoice (0.84 / 0.94 / 0.78) using empirically
  verified vocalization cues (e.g. [sigh] -> "Hhh...", never literal "Sigh..."). Whisper QC and captions strip tags.
- LONG FLOWING BREATHS: 52-word sentence-aligned chunks + 40 ms lead / 90 ms tail breath margins + 140 ms join gap
  (~270 ms natural breath pause) + 10 ms / 15 ms cosine edge fades.
- SPAWNED VRAM ISOLATION + SOCKET GUARD: each generation round runs inside a spawned child process so PyTorch/NVIDIA
  reclaims 100% of VRAM before Whisper checks the round. If WHISPER_SOCKET / WHISPER_SERVICE are set, socket activation
  is paused during Qwen GPU rounds so low-priority background jobs cannot respawn Whisper mid-load, and is always
  restored in finally:. Worker failures retry up to 3 times after waiting for VRAM.
- TRANSPARENT SM7B MASTERING (NO afftdn): gentle 70 Hz HPF + warm 160 Hz / airy 3.2 kHz / -0.8 dB 7 kHz EQ + soft
  1.6:1 glue compression + linear ebur128 -16 LUFS gain + -1.5 dBFS true-peak limiter. Preserves natural breaths,
  whispers, sighs, and laugh tails.
"""
import argparse, difflib, json, os, re, shutil, subprocess, sys, time, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MAX_WORDS, WPM, GAP_S, TRIES, ROUNDS = 52, 165, 0.14, 5, 3
LO, HI = 0.58, 1.90
SLACK = 1.6
CPS = 14.0
SIM = 0.70
TAKES = 3
SMALL = {"the", "a", "an", "his", "her", "their", "its", "and", "of", "to", "in", "on", "that", "this"}

CLIP_DB, CLIP_WIN = -45.0, 0.02
TAIL_THR, TAIL_WIN, FADE_S, PAD_S = 0.004, 0.04, 0.05, 0.09

MODE = os.environ.get("QWEN_MODE", "custom_voice").strip().lower()
SPEAKER = os.environ.get("QWEN_SPEAKER", "myvoice")
GEN_TEMP = float(os.environ.get("QWEN_TEMP", "0.84"))
GEN_TOP_P = float(os.environ.get("QWEN_TOP_P", "0.94"))
GEN_SUB_TEMP = float(os.environ.get("QWEN_SUB_TEMP", "0.78"))
GEN_REP_PEN = float(os.environ.get("QWEN_REP_PEN", "1.04"))
ANCHOR_ON = os.environ.get("QWEN_ANCHOR", "1") != "0"
ANCHOR_TEMP = float(os.environ.get("QWEN_ANCHOR_TEMP", "0.80"))
ANCHOR_TOP_P = float(os.environ.get("QWEN_ANCHOR_TOP_P", "0.92"))
ANCHOR_SUB_TEMP = float(os.environ.get("QWEN_ANCHOR_SUB_TEMP", "0.75"))
MASTER_ON = os.environ.get("QWEN_MASTER", "1") != "0"
NEED_MB = int(os.environ.get("QWEN_NEED_MB", "4900"))
LOCK = os.environ.get("QWEN_VOICE_LOCK", "/tmp/qwen_voice.lock")

STYLE_PRESETS = {
    "story": (
        "Warm, rich, soulful storyteller by firelight, natural unhurried human cadence, "
        "expressive dramatic phrasing and clear enunciation."
    ),
    "documentary": (
        "Warm, engaging documentary narrator telling a vivid historical story, natural human cadence, "
        "clear enunciation and subtle dramatic intrigue."
    ),
    "africa": (
        "Warm, engaging documentary narrator telling a vivid historical story, natural human cadence, "
        "clear enunciation and subtle dramatic intrigue."
    ),
    "science": (
        "Captivating, awe-struck science documentary narrator, crisp clear enunciation, "
        "rich wonder and punchy cinematic cadence."
    ),
    "deepfield": (
        "Captivating, awe-struck science documentary narrator, crisp clear enunciation, "
        "rich wonder and punchy cinematic cadence."
    ),
    "ranking": (
        "Wry, charismatic, animated host reacting with dry humor and natural conversational energy, "
        "punchy expressive pacing like talking to a friend."
    ),
    "hype": (
        "High-energy, amused, expressive host reacting to wild moments like a friend, "
        "punchy upbeat delivery and real vocal excitement."
    ),
}

TAG_ALIASES = {
    "laugh": "laugh", "laughter": "laugh", "laughs": "laugh", "laughing": "laugh",
    "chuckle": "chuckle", "chuckles": "chuckle", "snicker": "chuckle", "giggle": "chuckle",
    "sigh": "sigh", "sighs": "sigh", "exhale": "sigh",
    "whisper": "whisper", "whispers": "whisper", "whispering": "whisper",
    "gasp": "gasp", "gasps": "gasp", "shock": "gasp",
    "surprise": "gasp", "surprise-ah": "gasp", "surprise-oh": "gasp", "surprise-wa": "gasp",
    "scoff": "scoff", "scoffs": "scoff", "snort": "scoff", "dissatisfaction-hnn": "scoff",
    "excited": "excited", "hype": "excited", "question-ah": "excited",
    "solemn": "solemn", "sad": "solemn", "somber": "solemn",
    "warm": "warm", "tender": "warm",
}
_ANY_TAG_RE = re.compile(r"\[([a-zA-Z]+(?:[- ][a-zA-Z]+)?)\]")
EMOTE_FILLERS = {
    "ha", "haha", "hahaha", "hahahaha", "hah", "he", "hehe", "hh", "hhh",
    "hm", "hmm", "uh", "um", "ah", "ahh", "oh", "ohh", "whoa", "woah", "psh", "pfft",
}
_HYPE_RE = re.compile(r"(?:\?!|!|\b(?:no way|unbelievable|insane|jaw dropped|crazy)\b)", re.I)


def strip_tags(text: str) -> str:
    return re.sub(r"\s{2,}", " ", _ANY_TAG_RE.sub("", str(text))).strip()


def resolve_style_instruct(style: str | None = None, explicit_instruct: str | None = None) -> str:
    if explicit_instruct and explicit_instruct.strip():
        return explicit_instruct.strip()
    key = (style or "story").strip().lower()
    return STYLE_PRESETS.get(key, STYLE_PRESETS["story"])


def prepare_chunk(raw_text: str, style: str = "story", explicit_instruct: str | None = None,
                  is_last: bool = False, total_chunks: int = 1) -> dict:
    base_inst = resolve_style_instruct(style, explicit_instruct)
    raw = str(raw_text).strip()
    found = [(m.start(), m.end(), TAG_ALIASES[m.group(1).strip().lower()])
             for m in _ANY_TAG_RE.finditer(raw) if m.group(1).strip().lower() in TAG_ALIASES]
    check_text = strip_tags(raw)
    st_key = (style or "story").strip().lower()

    if not found:
        inst = base_inst
        n_words = len(check_text.split())
        if is_last and total_chunks >= 2 and n_words <= 14 and st_key in ("story", "documentary", "africa", "science", "deepfield"):
            inst = base_inst + " Unhurried, resonant closing cadence with quiet weight."
        elif st_key in ("ranking", "hype") and _HYPE_RE.search(check_text):
            inst = "High energy, genuinely amazed and amused, punchy upbeat delivery with expressive rising pitch."
        return {
            "spoken": check_text, "check": check_text, "instruct": inst, "style": st_key,
            "is_whisper": False, "has_emote": False, "explicit_emote": False,
        }

    first_pos, _, primary = found[0]
    at_start = first_pos <= 2

    def _sub_tag(m):
        canon = TAG_ALIASES.get(m.group(1).strip().lower())
        if not canon:
            return ""
        is_start = m.start() <= 2
        if canon == "laugh":
            return "Hahaha—" if is_start else ", haha, "
        if canon == "chuckle":
            return "Haha, " if is_start else ", haha, "
        if canon == "sigh":
            return "Hhh... " if is_start else "... Hhh... "
        if canon == "gasp":
            after = raw[m.end():].lstrip()
            if re.match(r"^(whoa|woah|wait|oh)\b", after, re.I):
                return ""
            return "Whoa—" if is_start else ", whoa—"
        if canon == "scoff":
            return "Hah, " if is_start else ", hah, "
        return ""

    spoken = _ANY_TAG_RE.sub(_sub_tag, raw)
    spoken = re.sub(r"\s+,", ",", spoken)
    spoken = re.sub(r",\s*,+", ",", spoken)
    spoken = re.sub(r"—\s+", "—", spoken)
    spoken = re.sub(r"([.!?])\s*,\s*(haha|hah|whoa)", r"\1 \2", spoken, flags=re.I)
    spoken = re.sub(r"Hahaha—\s*(?:hahaha|haha)\b[,!—\-]*\s*", "Hahaha—", spoken, flags=re.I)
    spoken = re.sub(r"\s{2,}", " ", spoken).strip()

    inst_map = {
        "laugh": (
            "Bursting into genuine warm laughter at the start, playful amused disbelief, smiling through every word, energetic and human."
            if at_start else
            "Warm, animated storyteller who breaks into genuine amused laughter mid-sentence, smiling and expressive."
        ),
        "chuckle": "Warm conversational storyteller who lets out a natural amused chuckle, smiling and playful.",
        "sigh": "Start with a deep, audible, weary exhale sigh; speak slowly with warm heartfelt emotion and quiet weight.",
        "whisper": "Very quiet, close-mic breathy suspenseful whisper, eerie slow pacing, hushed secretive tension.",
        "gasp": "Sharp surprised gasp at the start, sudden genuine shock and animated disbelief, expressive energetic voice.",
        "scoff": "Short dry scoffing laugh at the start, playful skeptical disbelief, relaxed charismatic conversational voice.",
        "excited": "High energy, genuinely amazed and excited, punchy upbeat delivery like reacting to an unbelievable moment.",
        "solemn": "Deeply reflective, heartfelt somber storytelling with warm tender gravity and unhurried emotional weight.",
        "warm": "Rich, warm, unhurried storyteller by firelight, deep natural cadence and tender human warmth.",
    }
    return {
        "spoken": spoken or check_text,
        "check": check_text,
        "instruct": inst_map.get(primary, base_inst),
        "style": st_key,
        "is_whisper": primary == "whisper",
        "has_emote": primary in ("laugh", "chuckle", "sigh", "gasp", "scoff"),
        "explicit_emote": True,
    }


def chunks(text, max_words=MAX_WORDS):
    sents = re.split(r"(?<=[.!?…])[\"”’)]?\s+", text.strip())
    out, cur = [], ""
    for s in sents:
        parts = [s]
        if len(s.split()) > max_words:
            parts, buf = [], ""
            for p in re.split(r"(?<=[,;:—])\s+", s):
                if buf and len((buf + " " + p).split()) > max_words:
                    parts.append(buf); buf = p
                else:
                    buf = (buf + " " + p).strip()
            if buf: parts.append(buf)
            parts = [" ".join(p.split()[i:i + max_words]) for p in parts for i in range(0, len(p.split()), max_words)]
        for p in parts:
            p_has_tag = bool(_ANY_TAG_RE.search(p))
            cur_has_tag = bool(_ANY_TAG_RE.search(cur)) if cur else False
            if cur and (p_has_tag or cur_has_tag) and strip_tags(cur) and strip_tags(p):
                out.append(cur); cur = p
            elif cur and len((cur + " " + p).split()) > max_words:
                out.append(cur); cur = p
            else:
                cur = (cur + " " + p).strip()
    if cur:
        if out and not strip_tags(cur):
            out[-1] = (out[-1] + " " + cur).strip()
        else:
            out.append(cur)
    return out


def expected_secs(text):
    clean = strip_tags(text)
    return max(len(clean.split()) / WPM * 60, len(re.sub(r"[^A-Za-z]", "", clean)) / CPS, 0.8)


def trim(w, sr, thr=0.005, pad=None, lead_pad=0.04, tail_pad=0.09):
    import numpy as np
    if pad is not None:
        lead_pad = tail_pad = pad
    idx = np.where(np.abs(w) > thr)[0]
    if not len(idx):
        return w
    out = w[max(0, idx[0] - int(lead_pad * sr)): min(len(w), idx[-1] + int(tail_pad * sr))].copy()
    fi = min(len(out) // 4, int(0.010 * sr))
    fo = min(len(out) // 4, int(0.015 * sr))
    if fi > 1:
        r_in = np.linspace(0.0, 1.0, fi, dtype=np.float32)
        out[:fi] *= r_in if out.ndim == 1 else r_in[:, None]
    if fo > 1:
        r_out = np.linspace(1.0, 0.0, fo, dtype=np.float32)
        out[-fo:] *= r_out if out.ndim == 1 else r_out[:, None]
    return out


def declick_tail(w, sr):
    import numpy as np
    x = np.asarray(w, dtype=np.float32)
    win = int(0.010 * sr)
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
    island_len = end_idx - i
    island_peak_db = float(bins[i + 1: end_idx + 1].max())
    valley_len, j = 0, i
    while j >= 0 and bins[j] <= -55.0:
        valley_len += 1; j -= 1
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
    import numpy as np
    n = int(CLIP_WIN * sr)
    if len(w) <= n: return False
    x = np.asarray(w[-n:], dtype=np.float64)
    x = x.mean(1) if x.ndim > 1 else x
    return 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9) > CLIP_DB


def release(w, sr):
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


def match_level(w, target_db=-20.0, max_gain_db=5.0):
    import numpy as np
    x = np.asarray(w, dtype=np.float32)
    if not len(x): return x
    mono = x.mean(1) if x.ndim > 1 else x
    active = mono[np.abs(mono) > 0.008]
    if len(active) < 400: return x
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)) + 1e-9)
    gain_db = max(-max_gain_db, min(max_gain_db, target_db - 20.0 * np.log10(rms)))
    y = x * float(10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(y)))
    ceil = float(10.0 ** (-1.5 / 20.0))
    if peak > ceil:
        y = y * (ceil / peak)
    return y.astype(np.float32)


def master_voice(wav_path: Path, sr: int = 24000) -> None:
    """Transparent SM7B-style vocal chain with LINEAR -16 LUFS gain (NO destructive afftdn)."""
    if not MASTER_ON:
        return
    wav_path = Path(wav_path)
    eq_tmp = wav_path.with_name(wav_path.stem + ".eq.wav")
    tmp = wav_path.with_name(wav_path.stem + ".master.wav")
    eq_af = (
        "highpass=f=70,"
        "equalizer=f=160:t=q:w=1.0:g=1.2,"
        "equalizer=f=3200:t=q:w=1.2:g=0.8,"
        "equalizer=f=7000:t=q:w=1.4:g=-0.8,"
        "acompressor=threshold=-20dB:ratio=1.6:attack=18:release=180:makeup=1.0,"
        "apad=pad_dur=0.14"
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
        gain_db = max(-8.0, min(8.0, -16.0 - float(vals[-1]))) if (vals and float(vals[-1]) > -60.0) else 0.0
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
_DECADES = {20: "twenties", 30: "thirties", 40: "forties", 50: "fifties",
            60: "sixties", 70: "seventies", 80: "eighties", 90: "nineties"}
UNITS = [(r"(?:km²|km2|sq\.?\s*km)\b", "square kilometres"), (r"(?:mi²|mi2|sq\.?\s*mi)\b", "square miles"),
         (r"GB\b", "gigabytes"), (r"TB\b", "terabytes"), (r"km/s\b", "kilometres per second"),
         (r"km/h\b", "kilometres per hour"), (r"mph\b", "miles per hour"),
         (r"km\b", "kilometres"), (r"kg\b", "kilograms"), (r"°\s*C\b", "degrees celsius"),
         (r"°\s*F\b", "degrees fahrenheit"), (r"°", "degrees"), (r"%", "percent")]


def n2w(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + n2w(n % 100))
    for size, name in ((10 ** 12, "trillion"), (10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size and n < size * 1000:
            return n2w(n // size) + " " + name + ("" if n % size == 0 else " " + n2w(n % size))
    return " ".join(ONES[int(d)] for d in str(n))


def _decade(m):
    y = int(m.group(1)); hi, lo = y // 100, y % 100
    return f" {n2w(hi)} {_DECADES[lo]} " if lo in _DECADES else f" {n2w(y)}s "


def _year(m):
    y = int(m.group(1)); hi, lo = y // 100, y % 100
    if lo == 0: return f" {n2w(hi)} hundred "
    if lo < 10: return f" {n2w(hi)} oh {n2w(lo)} "
    return f" {n2w(hi)} {n2w(lo)} "


def _num(m):
    whole, frac = re.sub(r"[,\s]", "", m.group(1)), m.group(2)
    out = n2w(int(whole))
    if frac:
        out += " point " + " ".join(ONES[int(d)] for d in frac)
    return " " + out + " "


def _strip_accents(t: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", t) if not unicodedata.combining(ch))


def words(t):
    t = _strip_accents(t.replace("’", "'"))
    t = re.sub(r"(\d)\s?bn\b", r"\1 billion", t, flags=re.I)
    for pat, rep in UNITS:
        t = re.sub(r"(?<=[\d\s])" + pat, " " + rep, t)
    t = re.sub(r"\b(1[1-9][2-9]0)'?s\b", _decade, t)
    t = re.sub(r"\b(1[1-9]\d{2})\b", _year, t)
    t = re.sub(r"(\d{1,3}(?:[,   ]\d{3})+(?!\d)|\d+)(?:\.(\d+))?", _num, t)
    t = re.sub(r"[^A-Za-z' -]+", " ", t).replace("-", "")
    return [w.strip("'").lower() for w in t.split() if w.strip("'")]


def name_set(text):
    text = _strip_accents(text)
    names = {w.replace("-", "").lower() for w in re.findall(r"\b\w+(?:-\w+)+\b", text)}
    for m in re.finditer(r"(?<![.!?]\s)\b([A-Z][a-z]+)", text.strip()):
        if m.start() > 0: names.add(m.group(1).lower())
    return names


def word_check(script, heard, must=None, has_emote=False):
    clean_script = strip_tags(script)
    s, h, names = words(clean_script), words(heard), name_set(clean_script)
    if has_emote:
        s_set = set(s)
        h = [w for w in h if w in s_set or w not in EMOTE_FILLERS]
    probs = []
    flat = re.sub(r"[^a-z]", "", heard.lower())
    for spoken, forms in (must or {}).items():
        if spoken.lower() in clean_script.lower() and not any(f in flat for f in forms):
            probs.append(f"'{spoken}' heard '{heard}'")
    for op, a, b, c, d in difflib.SequenceMatcher(None, s, h, autojunk=False).get_opcodes():
        if op in ("equal", "insert"): continue
        sim = difflib.SequenceMatcher(None, "".join(s[a:b]), "".join(h[c:d])).ratio()
        if not [w for w in s[a:b] if w not in names]:
            min_name_sim = 0.65 if b == len(s) else 0.50
            if op != "delete" and sim >= min_name_sim:
                continue
        if b - a == 1 and d - c <= 1 and s[a] in SMALL and (d == c or h[c] in SMALL): continue
        if sim >= SIM: continue
        probs.append(f"'{' '.join(s[a:b])}' heard '{' '.join(h[c:d])}'")
    return (not probs), probs


def whisper(on):
    svc = os.environ.get("WHISPER_SERVICE")
    sock = os.environ.get("WHISPER_SOCKET")
    proxy = os.environ.get("WHISPER_PROXY_SERVICE")
    if not (svc or sock):
        return
    if on:
        units = [u for u in (sock, svc) if u]
        subprocess.run(["sudo", "-n", "systemctl", "start", *units], check=False)
        import urllib.request
        base = os.environ.get("WHISPER_URL", "http://127.0.0.1:8020").rstrip("/")
        for _ in range(60):
            try:
                urllib.request.urlopen(base + "/health", timeout=3); return
            except Exception:
                time.sleep(2)
    else:
        units = [u for u in (sock, proxy, svc) if u]
        subprocess.run(["sudo", "-n", "systemctl", "stop", *units], check=False)
        if svc:
            for _ in range(40):
                if subprocess.run(["systemctl", "is-active", "--quiet", svc]).returncode != 0:
                    return
                time.sleep(0.25)


def gpu_lock():
    import fcntl
    f = open(LOCK, "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
        except OSError:
            if time.time() - t0 > 3600: raise RuntimeError("qwen voice lock busy for 60 min")
            time.sleep(10)


def wait_vram(need_mb=NEED_MB, minutes=20):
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


def _gen_round_worker(gen_jobs, mode, model_path, speaker, language, anchor_wav, anchor_txt,
                      ref, ref_text, cdir_str, rnd, res_file):
    """Run one generation round inside an isolated spawned process so exiting reclaims 100% of CUDA VRAM."""
    import numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    cdir = Path(cdir_str)
    m = Qwen3TTSModel.from_pretrained(model_path, device_map="cuda:0", dtype=torch.float16, attn_implementation="sdpa")
    prompt = None
    spk_emb = None
    narr_anchor = None
    run_anchor = None
    run_anc_path = cdir / "_run_anchor.pt"

    if mode == "icl":
        prompt = m.create_voice_clone_prompt(ref_audio=ref, ref_text=Path(ref_text).read_text().strip(),
                                             x_vector_only_mode=False)
    elif ANCHOR_ON:
        spk_id = m.model.config.talker_config.spk_id[speaker.lower()]
        spk_emb = m.model.talker.model.codec_embedding.weight[spk_id].detach().clone()
        if anchor_wav and anchor_txt and Path(anchor_wav).exists() and Path(anchor_txt).exists():
            aw, asr_sr = sf.read(str(anchor_wav), dtype="float32")
            if aw.ndim > 1:
                aw = aw.mean(1)
            acode = m.model.speech_tokenizer.encode(aw, sr=asr_sr).audio_codes[0].detach().clone()
            atxt = Path(anchor_txt).read_text(encoding="utf-8").strip()
            aref_ids = [m._tokenize_texts([m._build_ref_text(atxt)])[0]]
            narr_anchor = (acode, aref_ids)
        if run_anc_path.exists():
            try:
                saved = torch.load(str(run_anc_path), map_location="cpu")
                rref_ids = [m._tokenize_texts([m._build_ref_text(saved["text"])])[0]]
                run_anchor = (saved["code"].to(m.device), rref_ids)
            except Exception:
                run_anchor = None

    @torch.no_grad()
    def _gen_anchored(spoken_text, inst_text, acode, aref_ids, max_tok):
        input_ids = m._tokenize_texts([m._build_assistant_text(spoken_text)])
        instruct_ids = [m._tokenize_texts([m._build_instruct_text(inst_text)])[0]]
        vcp = {
            "ref_code": [acode], "ref_spk_embedding": [spk_emb],
            "x_vector_only_mode": [False], "icl_mode": [True],
        }
        gen_kwargs = m._merge_generate_kwargs(
            max_new_tokens=max_tok,
            temperature=ANCHOR_TEMP, top_p=ANCHOR_TOP_P, top_k=50,
            subtalker_temperature=ANCHOR_SUB_TEMP, subtalker_top_p=ANCHOR_TOP_P,
            repetition_penalty=GEN_REP_PEN,
        )
        codes_list, _ = m.model.generate(
            input_ids=input_ids, instruct_ids=instruct_ids, ref_ids=aref_ids,
            voice_clone_prompt=vcp, languages=[language], non_streaming_mode=True, **gen_kwargs,
        )
        new_codes = codes_list[0]
        cat_codes = torch.cat([acode.to(new_codes.device), new_codes], dim=0)
        wavs_all, fs = m.model.speech_tokenizer.decode([{"audio_codes": cat_codes}])
        wav_full = np.asarray(wavs_all[0], dtype=np.float32)
        cut = int(acode.shape[0] / max(cat_codes.shape[0], 1) * len(wav_full))
        out_wav = wav_full[cut:].copy()
        del codes_list, new_codes, cat_codes, wavs_all, wav_full
        torch.cuda.empty_cache()
        return out_wav, fs

    cands_out, state_out = {}, {}
    for key, prep, st in gen_jobs:
        key = tuple(key)
        st = dict(st)
        spoken, inst = prep["spoken"], prep["instruct"]
        st_key = prep.get("style", "story")
        has_emote, is_whisper = prep["has_emote"], prep["is_whisper"]
        explicit_emote = prep.get("explicit_emote", False)
        n = len(prep["check"].split())
        exp = expected_secs(prep["check"])
        slack = SLACK + (2.0 if (has_emote or is_whisper) else 0.0)
        base = cdir / f"{key[0]}_c{key[1]:02d}.wav"
        is_narr_style = st_key in ("story", "documentary", "africa", "science", "deepfield")
        active_anchor = None
        if mode != "icl" and ANCHOR_ON and not explicit_emote:
            active_anchor = narr_anchor if (is_narr_style and narr_anchor is not None) else run_anchor

        cands_k = []
        for j in range(1 if rnd == 0 else TAKES):
            closest = None
            for tr in range(TRIES):
                torch.manual_seed(7 + 1000 * st["tries"] + key[1]); st["tries"] += 1
                max_tok = int((exp + slack) * 12.5 * 2.3) + 60
                if mode == "icl":
                    w, sr = m.generate_voice_clone(
                        text=prep["check"], language=language, voice_clone_prompt=prompt,
                        max_new_tokens=max_tok, temperature=GEN_TEMP, top_p=GEN_TOP_P,
                        subtalker_temperature=GEN_SUB_TEMP, subtalker_top_p=GEN_TOP_P,
                        repetition_penalty=GEN_REP_PEN,
                    )
                    w = np.asarray(w[0], dtype=np.float32)
                elif active_anchor is not None:
                    w, sr = _gen_anchored(spoken, inst, active_anchor[0], active_anchor[1], max_tok)
                else:
                    w, sr = m.generate_custom_voice(
                        text=spoken, speaker=speaker, language=language, instruct=inst,
                        non_streaming_mode=True, max_new_tokens=max_tok,
                        temperature=GEN_TEMP, top_p=GEN_TOP_P, top_k=50,
                        subtalker_temperature=GEN_SUB_TEMP, subtalker_top_p=GEN_TOP_P,
                        repetition_penalty=GEN_REP_PEN,
                    )
                    w = np.asarray(w[0], dtype=np.float32)
                w = trim(w, sr); d = len(w) / sr
                inr, clip = LO * exp <= d <= HI * exp + slack, clipped(w, sr)
                rank = (not inr, clip, abs(d - exp))
                if closest is None or rank < closest[2]: closest = (w, d, rank)
                if inr and not clip: break
                if clip and inr:
                    st["clip_rereads"] = st.get("clip_rereads", 0) + 1
                    print(f"  {key[0]} chunk {key[1]}: ends mid-word -> re-read", flush=True)
                    continue
                st["len_rereads"] += 1
                print(f"  {key[0]} chunk {key[1]}: {d:.1f}s for {n} words (expected {exp:.1f}s) -> re-read", flush=True)
            else:
                w = closest[0]
            w_out = release(w, sr)
            f = base if rnd == 0 else base.with_name(f"{base.stem}_t{j}.wav")
            sf.write(f, w_out, sr); cands_k.append(str(f))
            if (mode != "icl" and ANCHOR_ON and run_anchor is None and not explicit_emote
                    and (not is_narr_style or narr_anchor is None) and n >= 4 and len(w_out) / sr >= 2.0):
                try:
                    rcode = m.model.speech_tokenizer.encode(w_out, sr=sr).audio_codes[0].detach().clone()
                    torch.save({"code": rcode.cpu(), "text": spoken}, str(run_anc_path))
                    rref_ids = [m._tokenize_texts([m._build_ref_text(spoken)])[0]]
                    run_anchor = (rcode, rref_ids)
                except Exception:
                    pass
        (cdir / f"{key[0]}_c{key[1]:02d}.txt").write_text(f"v4:{mode}:{spoken}\n{inst}")
        kstr = f"{key[0]} {key[1]}"
        cands_out[kstr] = cands_k
        state_out[kstr] = st
    Path(res_file).write_text(json.dumps({"cands": cands_out, "state": state_out}))


def main():
    import multiprocessing as mp, numpy as np, soundfile as sf
    import asr
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--model", default=os.environ.get("QWEN_MODEL"))
    ap.add_argument("--speaker", default=SPEAKER)
    ap.add_argument("--language", default=os.environ.get("QWEN_LANGUAGE", "English"))
    ap.add_argument("--style", default=os.environ.get("QWEN_STYLE", "story"))
    ap.add_argument("--instruct", default=None)
    ap.add_argument("--anchor-wav", default=os.environ.get("QWEN_ANCHOR_WAV", ""))
    ap.add_argument("--anchor-txt", default=os.environ.get("QWEN_ANCHOR_TXT", ""))
    ap.add_argument("--ref", default=os.environ.get("QWEN_REF", ""))
    ap.add_argument("--ref-text", default=os.environ.get("QWEN_REF_TEXT", ""))
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if not a.model:
        raise SystemExit("Pass --model or set QWEN_MODEL (see config.example.env)")

    out = Path(a.out); cdir = out / "chunks"; cdir.mkdir(parents=True, exist_ok=True)
    items = [i for i in json.load(open(a.inp, encoding="utf-8")) if not a.ids or i["id"] in a.ids]

    todo, preps = {}, {}
    for it in items:
        chs = chunks(it["text"])
        it_style = it.get("style") or a.style or "story"
        it_inst = it.get("instruct") or a.instruct
        for k, c in enumerate(chs):
            key = (it["id"], k)
            todo[key] = c
            preps[key] = prepare_chunk(c, style=it_style, explicit_instruct=it_inst,
                                       is_last=(k == len(chs) - 1), total_chunks=len(chs))

    musts = {it["id"]: it.get("must") or {} for it in items}
    state = {
        key: {
            "text": preps[key]["check"], "spoken": preps[key]["spoken"], "instruct": preps[key]["instruct"],
            "tries": 0, "len_rereads": 0, "word_rereads": 0, "ok": False, "probs": [],
        }
        for key in todo
    }
    lock = None
    pending = list(todo)
    try:
        for rnd in range(ROUNDS + 1):
            if not pending: break
            def _have(k):
                w, t = cdir / f"{k[0]}_c{k[1]:02d}.wav", cdir / f"{k[0]}_c{k[1]:02d}.txt"
                sig = f"v4:{MODE}:{preps[k]['spoken']}\n{preps[k]['instruct']}"
                if not (w.exists() and t.exists() and t.read_text() == sig):
                    return False
                x, r = sf.read(w, dtype="float32")
                return not clipped(x, r)
            gen = [k for k in pending if not (a.resume and rnd == 0 and _have(k))]
            t0 = time.time()
            cands = {}
            if gen:
                if lock is None: lock = gpu_lock()
                res_file = out / f"_round{rnd}_res.json"
                gen_jobs = [(k, preps[k], state[k]) for k in gen]
                ctx = mp.get_context("spawn")
                for w_attempt in range(3):
                    whisper(False)
                    wait_vram()
                    res_file.unlink(missing_ok=True)
                    proc = ctx.Process(
                        target=_gen_round_worker,
                        args=(gen_jobs, MODE, a.model, a.speaker, a.language,
                              a.anchor_wav, a.anchor_txt, a.ref, a.ref_text, str(cdir), rnd, str(res_file)),
                    )
                    proc.start()
                    proc.join()
                    if proc.exitcode == 0 and res_file.exists():
                        break
                    if w_attempt < 2:
                        print(f"  [qwen] worker exited {proc.exitcode} (attempt {w_attempt+1}/3) — retrying...", flush=True)
                        time.sleep(10)
                else:
                    raise RuntimeError(f"Qwen worker failed (exit {proc.exitcode})")
                res = json.loads(res_file.read_text())
                res_file.unlink(missing_ok=True)
                for kstr, paths in res["cands"].items():
                    cid, idx = kstr.split(" ")
                    k = (cid, int(idx))
                    cands[k] = [Path(x) for x in paths]
                    state[k].update(res["state"][kstr])
            print(f"round {rnd}: read {sum(len(v) for v in cands.values())} takes in {time.time()-t0:.0f}s", flush=True)
            whisper(True)
            nxt = []
            for key in pending:
                base = cdir / f"{key[0]}_c{key[1]:02d}.wav"
                best = None
                for f in cands.get(key, [base]):
                    heard = asr.asr(f)
                    ok, probs = word_check(preps[key]["check"], heard, musts[key[0]], has_emote=preps[key]["has_emote"])
                    if best is None or (ok, -len(probs)) > (best[1], -len(best[2])):
                        best = (f, ok, probs, heard)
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
        sock = os.environ.get("WHISPER_SOCKET")
        if sock:
            subprocess.run(["sudo", "-n", "systemctl", "start", sock], check=False)
        if lock is not None:
            try: lock.close()
            except Exception: pass

    for it in items:
        parts, sr = [], 24000
        keys = sorted(k for k in todo if k[0] == it["id"])
        for idx_k, k in enumerate(keys):
            w, sr = sf.read(cdir / f"{k[0]}_c{k[1]:02d}.wav", dtype="float32")
            w = match_level(w, target_db=-23.5, max_gain_db=2.5) if preps[k]["is_whisper"] else match_level(w, target_db=-20.0, max_gain_db=5.0)
            parts.append(w)
            if idx_k < len(keys) - 1:
                next_k = keys[idx_k + 1]
                next_is_closing = (
                    idx_k == len(keys) - 2 and len(keys) >= 3
                    and len(preps[next_k]["check"].split()) <= 14
                    and (it.get("style") or a.style or "story") in ("story", "documentary", "africa", "science", "deepfield")
                )
                parts.append(np.zeros(int((0.24 if next_is_closing else GAP_S) * sr), np.float32))
        dst = out / f"{it['id']}.wav"
        sf.write(dst, np.concatenate(parts), sr)
        master_voice(dst, sr)

    rep = [{"id": k[0], "chunk": k[1], **v} for k, v in state.items()]
    json.dump(rep, open(out / "report.json", "w", encoding="utf-8"), indent=1)
    bad = [r for r in rep if not r["ok"]]
    print(f"DONE chunks {len(rep)} | length re-reads {sum(r['len_rereads'] for r in rep)} | word re-reads "
          f"{sum(r['word_rereads'] for r in rep)} | still flagged {len(bad)}", flush=True)
    for r in bad:
        print("  FLAGGED", r["id"], r["chunk"], r["probs"], "| heard:", r.get("heard"), flush=True)


if __name__ == "__main__":
    main()
