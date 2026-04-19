"""
Text-to-Speech Service — Tiered Fallback
==========================================
Priority order:
  1. ElevenLabs API  (highest quality, most human-sounding)
  2. Edge-TTS        (free, decent Microsoft Neural voices)
  3. Coqui TTS       (fully local, last resort fallback)

When ElevenLabs quota is exhausted (HTTP 401/429), it automatically
falls back to edge-tts for the remainder of the session.
"""

import uuid
import asyncio
import threading
import os
from loguru import logger

# Resolve the output directory relative to the project root
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Session-level flag: if ElevenLabs fails once (quota/auth), skip it for the rest
_elevenlabs_disabled = False


def _try_elevenlabs(text: str, save_dir: str) -> str | None:
    """Attempt TTS via ElevenLabs API. Returns filepath on success, None on failure."""
    global _elevenlabs_disabled
    if _elevenlabs_disabled:
        return None

    try:
        from elevenlabs.client import ElevenLabs
    except ImportError:
        logger.debug("elevenlabs package not installed. Skipping.")
        _elevenlabs_disabled = True
        return None

    api_key = os.environ.get("ELEVENLABS_API_KEY", "")
    if not api_key:
        logger.debug("ELEVENLABS_API_KEY not set. Skipping ElevenLabs.")
        _elevenlabs_disabled = True
        return None

    try:
        client = ElevenLabs(api_key=api_key)
        filename = os.path.join(save_dir, f"audio_{uuid.uuid4().hex}.mp3")

        # Sarah — Mature, Reassuring, Confident (premade, works on free tier)
        # Upgrade to paid plan to use: Lauren (DODLEQrClDo8wCz460ld) — Friendly, Comforting and Soft
        audio = client.text_to_speech.convert(
            text=text,
            voice_id="EXAVITQu4vr4xnSDxMaL",
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128",
        )

        with open(filename, "wb") as f:
            for chunk in audio:
                if chunk:
                    f.write(chunk)

        logger.success(f"ElevenLabs TTS generated: {filename}")
        return filename

    except Exception as e:
        error_str = str(e).lower()
        # Detect quota exhaustion or auth errors
        if any(kw in error_str for kw in ["401", "402", "429", "quota", "unauthorized", "limit", "exceeded", "payment_required"]):
            logger.warning(f"ElevenLabs quota/auth/plan issue: {e}. Disabling for this session.")
            _elevenlabs_disabled = True
        else:
            logger.error(f"ElevenLabs TTS failed: {e}. Falling back.")
        return None


def _try_edge_tts(text: str, save_dir: str) -> str | None:
    """Attempt TTS via Microsoft Edge Neural voices. Returns filepath on success, None on failure."""
    try:
        import edge_tts
    except ImportError:
        logger.debug("edge-tts not installed. Skipping.")
        return None

    VOICE = "en-US-AndrewMultilingualNeural"
    filename = os.path.join(save_dir, f"audio_{uuid.uuid4().hex}.mp3")

    try:
        async def _generate():
            communicate = edge_tts.Communicate(text, VOICE)
            await communicate.save(filename)

        def _run_in_thread():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            new_loop.run_until_complete(_generate())
            new_loop.close()

        t = threading.Thread(target=_run_in_thread)
        t.start()
        t.join()

        logger.success(f"Edge-TTS generated: {filename}")
        return filename
    except Exception as e:
        logger.error(f"Edge-TTS failed: {e}. Falling back.")
        return None


def _try_coqui_tts(text: str, save_dir: str) -> str | None:
    """Last resort: fully local Coqui TTS. Returns filepath on success, None on failure."""
    try:
        from TTS.api import TTS
    except ImportError:
        logger.error("Coqui TTS not installed. All TTS engines exhausted!")
        return None

    try:
        filename = os.path.join(save_dir, f"audio_{uuid.uuid4().hex}.wav")
        tts_model = TTS("tts_models/en/ljspeech/tacotron2-DDC")
        tts_model.tts_to_file(text=text, file_path=filename)
        logger.success(f"Coqui TTS generated: {filename}")
        return filename
    except Exception as e:
        logger.error(f"Coqui TTS failed: {e}.")
        return None


def text_to_speech(text: str, output_dir: str = None) -> str:
    """Converts text to speech using the best available TTS engine.

    Fallback chain: ElevenLabs → Edge-TTS → Coqui TTS

    Args:
        text: The text to convert to speech.
        output_dir: Optional directory to save the audio file. Defaults to output/.

    Returns:
        The path to the generated audio file, or an error message string.
    """
    save_dir = output_dir or OUTPUT_DIR

    # Tier 1: ElevenLabs (most human)
    result = _try_elevenlabs(text, save_dir)
    if result:
        return result

    # Tier 2: Edge-TTS (free, decent)
    result = _try_edge_tts(text, save_dir)
    if result:
        return result

    # Tier 3: Coqui TTS (local fallback)
    result = _try_coqui_tts(text, save_dir)
    if result:
        return result

    return "All TTS engines failed. No audio generated."