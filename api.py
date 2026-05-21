#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Run:
# conda run -n whisper_env env KMP_DUPLICATE_LIB_OK=TRUE uvicorn api:app --reload

import logging
import tempfile
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from pipeline import CallAnalysisPipeline

logging.basicConfig(level=logging.WARNING, format="%(levelname)s [%(name)s] %(message)s")

app = FastAPI(title="Call Center Analysis API")
pipeline = CallAnalysisPipeline()


# --- Response models ---

class ChunkAnalysis(BaseModel):
    transcript: str
    summary: str | None = None
    customer_intent: str | None = None
    sentiment: str | None = None
    agent_quality_confidence: float | None = None


class CallAnalysis(BaseModel):
    transcript: str
    summary: str | None = None
    customer_intent: str | None = None
    sentiment: str | None = None
    agent_quality_confidence: float | None = None
    decision: str


class TurnResult(BaseModel):
    speaker: str
    transcript: str
    chunks: list[ChunkAnalysis]
    decision: str


# --- Helpers ---

def _save_upload(file: UploadFile) -> str:
    suffix = Path(file.filename).suffix if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
        return tmp.name


# --- Endpoints ---

@app.post("/analyze", response_model=CallAnalysis)
def analyze(file: UploadFile = File(...)):
    tmp_path = _save_upload(file)
    try:
        result = pipeline.analyze(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return result


@app.post("/analyze/diarized", response_model=list[TurnResult])
def analyze_diarized(file: UploadFile = File(...)):
    tmp_path = _save_upload(file)
    try:
        result = pipeline.analyze_diarized(tmp_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return result
