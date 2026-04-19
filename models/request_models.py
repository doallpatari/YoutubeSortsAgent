from pydantic import BaseModel

class ChatRequest(BaseModel):
    message: str
    voice: bool = True