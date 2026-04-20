from fastapi import APIRouter
from models.request_models import ChatRequest, UploadFolderRequest
from services.job_service import process_job
from services.youtube_service import upload_folder_batch
from loguru import logger

router = APIRouter()

@router.post("/process")
def process(req: ChatRequest):
    logger.info(f"Received request on /process endpoint: '{req.message}' | voice={req.voice} | upload={req.upload}")
    result = process_job(req.message, req.voice, req.upload)
    logger.success("Request processed successfully.")
    return result

@router.post("/upload_folder")
def upload_folder(req: UploadFolderRequest):
    logger.info(f"Received request on /upload_folder endpoint: '{req.folder_path}'")
    result = upload_folder_batch(req.folder_path)
    return result