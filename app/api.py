
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image
from io import BytesIO
from app.schemas import InferenceRequest, InferenceResponse
from pipeline.pipeline import compose

App = FastAPI(title="Doc AI – Multimodal IE + Reasoning")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/infer", response_model=InferenceResponse)
async def infer(file: UploadFile = File(...), job_description: str | None = Form(default=None)):
    Raw = await file.read()
    Img = Image.open(BytesIO(raw)).convert("RGB")
    Out = compose(Img, {"job_description": job_description} if job_description else None)
    return JSONResponse(Out)
