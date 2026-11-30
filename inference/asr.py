"""Speech-to-text for the word check: any OpenAI-compatible /v1/audio/transcriptions endpoint
(faster-whisper-server, speaches, a local whisper.cpp server...). Set WHISPER_URL; default http://127.0.0.1:8020.

Long audio is sent in ~25 s pieces cut at the quietest 50 ms between 18 and 32 s, with trailing silence trimmed:
on whole 60 s takes Whisper invented words over padded silence that were never spoken; short pieces transcribe
exactly. (Chunks from qwen_vo.py are ~11 s, so they go in one piece.)
"""
import io
import json
import os
import urllib.request

ASR_URL = os.environ.get("WHISPER_URL", "http://127.0.0.1:8020").rstrip("/") + "/v1/audio/transcriptions"
ASR_MODEL = os.environ.get("WHISPER_MODEL", "whisper-1")


def _asr_bytes(wav_bytes, language="en"):
    b = "----qwenvoice"
    parts = [("model", ASR_MODEL), ("response_format", "json"), ("language", language), ("temperature", "0")]
    body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in parts)
    body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
             "Content-Type: audio/wav\r\n\r\n").encode() + wav_bytes + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(ASR_URL, data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read()).get("text", "").strip()


def asr(path, piece_s=25.0):
    import numpy as np
    import soundfile as sf
    x, sr = sf.read(str(path), always_2d=True)
    x = x.mean(axis=1)
    win = int(sr * 0.05)
    n = len(x) // win
    db = 20 * np.log10(np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(axis=1)) + 1e-9)
    loud = np.where(db > -42)[0]
    end = min(len(x), (int(loud[-1]) + 4) * win) if len(loud) else len(x)
    cuts, pos = [0], 0
    while end - pos > (piece_s + 8) * sr:
        lo, hi = int((pos + 18 * sr) // win), int((pos + 32 * sr) // win)
        pos = (lo + int(np.argmin(db[lo:hi]))) * win + win // 2
        cuts.append(pos)
    cuts.append(end)
    out = []
    for s, e in zip(cuts, cuts[1:]):
        buf = io.BytesIO()
        sf.write(buf, x[s:e], sr, format="WAV")
        out.append(_asr_bytes(buf.getvalue()))
    return " ".join(out)
