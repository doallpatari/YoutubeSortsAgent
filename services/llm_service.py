import requests
from loguru import logger

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3"

def ask_llm(prompt: str, format_schema: dict = None) -> str:
    logger.info(f"Sending prompt to LLM Model '{MODEL}' at {OLLAMA_URL}")
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }
    if format_schema:
        payload["format"] = format_schema

    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=900)
        
        if res.status_code == 200:
            logger.success("Received 200 OK from LLM.")
            return res.json()["response"]
        
        logger.error(f"LLM Error: Received status code {res.status_code} - {res.text}")
        return f"LLM Error: {res.text}"
    except Exception as e:
        logger.critical(f"FATAL Exception while connecting to LLM: {e}")
        return f"Connection Error: {e}"

def ask_vision_llm(prompt: str, base64_image: str) -> str:
    logger.info(f"Sending vision prompt to model 'llava' at {OLLAMA_URL}")
    payload = {
        "model": "llava",
        "prompt": prompt,
        "stream": False,
        "images": [base64_image]
    }

    try:
        res = requests.post(OLLAMA_URL, json=payload, timeout=900)
        
        if res.status_code == 200:
            logger.success("Received 200 OK from LlaVA.")
            return res.json()["response"]
        
        logger.error(f"LlaVA Error: Received status code {res.status_code} - {res.text}")
        return f"LlaVA Error: {res.text}"
    except Exception as e:
        logger.critical(f"FATAL Exception while connecting to LlaVA: {e}")
        return f"Vision Connection Error: {e}"