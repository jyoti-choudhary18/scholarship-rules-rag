"""REST API. Run with: uvicorn api:app --reload, then open http://127.0.0.1:8000/docs"""
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.assistant import Assistant


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant()
    yield


app = FastAPI(title="Scholarship Rules Assistant", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300,
                          examples=["What is the income limit for Pragati?"])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/schemes")
def schemes(request: Request):
    return sorted({c.scheme for c in request.app.state.assistant.retriever.chunks})


@app.post("/ask")
def ask(body: Question, request: Request):
    try:
        return request.app.state.assistant.ask(body.question)
    except httpx.HTTPError as error:
        raise HTTPException(502, "The language model did not respond") from error
