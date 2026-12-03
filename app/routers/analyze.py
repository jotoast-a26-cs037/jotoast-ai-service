from fastapi import APIRouter

from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.services.analyzer import analyze

router = APIRouter()


@router.post("/analyze-video", response_model=AnalyzeResponse, response_model_by_alias=True)
def analyze_video(req: AnalyzeRequest):
    return analyze(req)
