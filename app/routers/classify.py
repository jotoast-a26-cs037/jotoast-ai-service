from fastapi import APIRouter

from app.schemas import ClassifyRequest, ClassifyResponse
from app.services.classifier import classify_text

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse, response_model_by_alias=True)
def classify(req: ClassifyRequest):
    return classify_text(req.text)
