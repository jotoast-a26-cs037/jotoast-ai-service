from fastapi import FastAPI

from app.routers import analyze, classify

app = FastAPI(title="Jotoast AI Service", version="0.1.0")

app.include_router(classify.router)
app.include_router(analyze.router)


@app.get("/health")
def health():
    return {"status": "ok", "service": "jotoast-ai-service"}
