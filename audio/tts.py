import sys
import os
import uuid
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import torch
from pydub import AudioSegment

# Limit per-thread PyTorch parallelism so concurrent TTS workers share the CPU efficiently
torch.set_num_threads(6)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
KOKOCLONE_DIR = WORKSPACE_ROOT / "kokoclone"
if str(KOKOCLONE_DIR) not in sys.path:
    sys.path.insert(0, str(KOKOCLONE_DIR))

pipeline = None
cloner = None
cached_ref_wavs: Dict[str, Any] = {}

DEFAULT_VOICE = os.environ.get("KOKORO_VOICE", "af_heart")
DEFAULT_LANG_CODE = os.environ.get("KOKORO_LANG_CODE", "a")  # 'a' for American English, 'b' for British English
USE_KOKOCLONE = os.environ.get("USE_KOKOCLONE", "false").lower() in ("true", "1", "yes")
DEFAULT_REF_VOICE = os.environ.get("KOKOCLONE_REF_VOICE", "E-girl.mp3")

cancelled_sessions = set()

def get_pipeline():
    global pipeline
    if pipeline is None:
        print(f"Loading Kokoro KPipeline (voice={DEFAULT_VOICE}, lang_code={DEFAULT_LANG_CODE}) for the Backend...")
        from kokoro import KPipeline
        pipeline = KPipeline(lang_code=DEFAULT_LANG_CODE)
        print("Kokoro KPipeline loaded successfully.")
    return pipeline

# --- Heavy KokoClone 1-shot voice cloning commented out for low latency ---
# def get_cloner():
#     global cloner
#     if cloner is None:
#         print("Loading KokoClone voice conversion engine for the Backend...")
#         from core.cloner import KokoClone
#         orig_ensure = getattr(KokoClone, "_ensure_file", None)
#         def _safe_ensure_file(self, folder, filename):
#             candidates = [
#                 WORKSPACE_ROOT / folder / filename,
#                 KOKOCLONE_DIR / folder / filename,
#                 Path(folder) / filename
#             ]
#             for c in candidates:
#                 if c.exists():
#                     return str(c)
#             if orig_ensure:
#                 try:
#                     return orig_ensure(self, folder, filename)
#                 except Exception:
#                     pass
#             return ""
#         KokoClone._ensure_file = _safe_ensure_file
#         cloner = KokoClone()
#         print("KokoClone loaded successfully.")
#     return cloner
#
# def get_ref_wav(ref_name_or_path: Optional[str] = None):
#     ref_name = ref_name_or_path or DEFAULT_REF_VOICE
#     if ref_name in cached_ref_wavs:
#         return cached_ref_wavs[ref_name]
#     c = get_cloner()
#     from kanade_tokenizer import load_audio
#     path_candidates = [
#         Path(ref_name),
#         KOKOCLONE_DIR / "Voices" / ref_name,
#         KOKOCLONE_DIR / "Voices" / f"{ref_name}.mp3",
#         WORKSPACE_ROOT / ref_name
#     ]
#     actual_path = None
#     for p in path_candidates:
#         if p.exists():
#             actual_path = str(p)
#             break
#     if not actual_path:
#         voices_dir = KOKOCLONE_DIR / "Voices"
#         if voices_dir.exists():
#             files = list(voices_dir.glob("*.mp3")) + list(voices_dir.glob("*.wav"))
#             if files:
#                 actual_path = str(files[0])
#     if not actual_path:
#         raise FileNotFoundError(f"Reference voice '{ref_name}' could not be found.")
#     ref_wav = load_audio(actual_path, sample_rate=c.sample_rate).to(c.device)
#     cached_ref_wavs[ref_name] = ref_wav
#     return ref_wav

def trim_silence(pcm_bytes: bytes, threshold=0.01) -> bytes:
    if not pcm_bytes:
        return pcm_bytes
    audio = np.frombuffer(pcm_bytes, dtype=np.int16)
    amp_thresh = int(threshold * 32768)
    non_silent = np.abs(audio) > amp_thresh
    if not np.any(non_silent):
        return pcm_bytes
    start_idx = np.argmax(non_silent)
    end_idx = len(audio) - np.argmax(non_silent[::-1])
    # 50ms padding at 24kHz
    pad = 1200
    start_idx = max(0, start_idx - pad)
    end_idx = min(len(audio), end_idx + pad)
    return audio[start_idx:end_idx].tobytes()

def generate_pcm_bytes(
    text: str,
    lang: str = "en",
    session_id: Optional[str] = None,
    voice: Optional[str] = None,
    clone: Optional[bool] = None,
    ref_voice: Optional[str] = None
) -> bytes:
    """
    Generates audio entirely in-memory using native Kokoro TTS and returns raw 24kHz PCM 16-bit Mono bytes.
    (Heavy 1-shot KokoClone voice conversion commented out for ultra-low latency).
    Appends a natural 200ms silence pause at the end for pacing between chunks.
    """
    if session_id and session_id in cancelled_sessions:
        return b""

    try:
        # Fast native Kokoro generation
        p = get_pipeline()
        chosen_voice = voice or DEFAULT_VOICE
        generator = p(text, voice=chosen_voice, speed=1.0)
        chunks = []
        for gs, ps, audio in generator:
            if session_id and session_id in cancelled_sessions:
                return b""
            if audio is not None and len(audio) > 0:
                if isinstance(audio, torch.Tensor):
                    audio = audio.detach().cpu().numpy()
                chunks.append(audio)
        if not chunks:
            return b""
        samples = np.concatenate(chunks)
        pcm_int16 = np.clip(samples * 32768.0, -32768, 32767).astype(np.int16)

        trimmed = np.frombuffer(trim_silence(pcm_int16.tobytes()), dtype=np.int16)

        # Append 200ms of silence for natural pacing between chunks
        PAUSE_SAMPLES = int(0.2 * 24000)  # 200ms at 24kHz
        silence = np.zeros(PAUSE_SAMPLES, dtype=np.int16)

        return np.concatenate([trimmed, silence]).tobytes()
    except Exception as e:
        print(f"[TTS ERROR] Failed to generate PCM bytes for text '{text[:30]}...': {e}")
        return b""


def generate_mp3_audio(
    text: str,
    lang: str = "en",
    voice: Optional[str] = None,
    clone: Optional[bool] = None,
    ref_voice: Optional[str] = None
) -> str:
    """
    Generates audio from text, converts to mp3, and returns the path to the mp3 file.
    """
    temp_mp3 = f"/tmp/{uuid.uuid4()}.mp3"
    pcm_bytes = generate_pcm_bytes(text=text, lang=lang, voice=voice, clone=clone, ref_voice=ref_voice)
    if not pcm_bytes:
        # Generate 0.5s empty audio if failed
        silence = np.zeros(12000, dtype=np.int16)
        pcm_bytes = silence.tobytes()

    audio = AudioSegment(
        data=pcm_bytes,
        sample_width=2,
        frame_rate=24000,
        channels=1
    )
    audio.export(temp_mp3, format="mp3")
    return temp_mp3

def set_voice_mode(use_kokoclone: bool, voice: Optional[str] = None, ref_voice: Optional[str] = None):
    """Dynamically set the voice mode and default voice parameters."""
    global USE_KOKOCLONE, DEFAULT_VOICE, DEFAULT_REF_VOICE
    USE_KOKOCLONE = use_kokoclone
    if voice:
        DEFAULT_VOICE = voice
    if ref_voice:
        DEFAULT_REF_VOICE = ref_voice

def list_available_voices() -> Dict[str, Any]:
    """Returns a catalog of native Kokoro voices and available KokoClone voice targets."""
    native_voices = [
        "af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky",
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx", "am_puck",
        "bf_alice", "bf_emma", "bf_isabella", "bm_daniel", "bm_fable", "bm_george", "bm_lewis"
    ]
    cloned_voices = []
    voices_dir = KOKOCLONE_DIR / "Voices"
    if voices_dir.exists():
        cloned_voices = [f.name for f in voices_dir.iterdir() if f.suffix.lower() in (".mp3", ".wav")]

    return {
        "use_kokoclone": USE_KOKOCLONE,
        "default_native_voice": DEFAULT_VOICE,
        "default_clone_voice": DEFAULT_REF_VOICE,
        "native_voices": native_voices,
        "cloned_voices": cloned_voices
    }
