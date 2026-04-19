from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from routes.process import router
from loguru import logger
import sys
import os
import glob

# Configure logger
logger.remove()
logger.add(sys.stdout, level="DEBUG", format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>")

logger.info("Initializing FastAPI Application: AI Agent (Local LLM + TTS)")

# Ensure output directory exists for generated clips and audio
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
logger.info(f"Output directory confirmed: {OUTPUT_DIR}")

app = FastAPI(title="AI Agent (Local LLM + TTS)")

app.include_router(router)


@app.on_event("startup")
def startup_cleanup():
    """Cleans up stale temporary audio files from the project root on server boot."""
    project_root = os.path.dirname(__file__)
    patterns = [
        os.path.join(project_root, "audio_*.mp3"),
        os.path.join(project_root, "audio_*.wav"),
        os.path.join(project_root, "temp_whisper_*.wav"),
    ]
    
    removed = 0
    for pattern in patterns:
        for stale_file in glob.glob(pattern):
            try:
                os.remove(stale_file)
                removed += 1
                logger.debug(f"Cleaned up stale file: {stale_file}")
            except Exception as e:
                logger.warning(f"Could not remove stale file {stale_file}: {e}")
    
    if removed:
        logger.info(f"Startup cleanup: removed {removed} stale temporary file(s) from project root.")
    else:
        logger.info("Startup cleanup: no stale temporary files found.")


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting Uvicorn server on port 8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)