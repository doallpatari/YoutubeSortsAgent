from fastapi import APIRouter
from models.request_models import ChatRequest
from services.job_service import process_job
from loguru import logger

router = APIRouter()

@router.post("/process")
def process(req: ChatRequest):
    logger.info(f"Received request on /process endpoint: '{req.message}' | voice={req.voice}")
    result = process_job(req.message, req.voice)
    logger.success("Request processed successfully.")
    return result