
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class InferenceRequest(BaseModel):
    job_description: Optional[str] = Field(None, description="Provide for resume ranking")

class InferenceResponse(BaseModel):
    document_type: str
    fields_extracted: Dict[str, Any]
    decision: str
    confidence_score: float
    notes: list[str]
    explainability_map: Optional[str]
    model_used: Optional[str]
