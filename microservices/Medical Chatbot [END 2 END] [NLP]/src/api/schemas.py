from pydantic import BaseModel
from typing import List

class PredictRequest(BaseModel):
    sentence: str
    user_symptoms: List[str] = []

class PredictResponse(BaseModel):
    response: str
    updated_symptoms: List[str]
