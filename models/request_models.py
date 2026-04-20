from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    voice: bool = True
    upload: bool = False

class UploadFolderRequest(BaseModel):
    folder_path: str