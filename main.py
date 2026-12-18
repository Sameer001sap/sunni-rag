from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from agent import ask_agent

app = FastAPI(title="Maslak-e-Ala Hazrat Research AI")
BASE_DIR = Path(__file__).resolve().parent


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1500)
    reply_lang: Literal["auto", "english", "hinglish"] = "auto"


@app.api_route("/", methods=["GET", "HEAD"])
def home():
    html_file = BASE_DIR / "index.html"
    if html_file.exists():
        return FileResponse(html_file)
    return JSONResponse({"status": "running", "message": "UI coming in next step."})


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/ask")
def ask(req: AskRequest):
    try:
        return ask_agent(req.query.strip(), reply_lang=req.reply_lang)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")