import os
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from guardrails.pipeline import guarded_call

app = FastAPI(title="LLM Guardrail API")


class GuardRequest(BaseModel):
    query: str
    context: str = ""


@app.post("/guard")
def guard(request: GuardRequest):
    try:
        return guarded_call(request.query, request.context)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
