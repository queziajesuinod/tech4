"""API principal — orquestra upload e disparo dos pipelines de análise."""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from anomaly.detector import AnomalyDetector
from audio.pipeline import AudioPipeline
from cloud.blob_storage import upload_file
from docs.contract import FusionResult, ModalityScore
from fusion.fuser import LateFuser
from text.pipeline import TextPipeline
from video.pipeline import VideoPipeline

app = FastAPI(
    title="Tech4 — IA Multimodal para Saúde da Mulher",
    version="1.0.0",
    description="Pipeline multimodal de análise de vídeo, áudio e texto clínico.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

video_pipeline = VideoPipeline()
audio_pipeline = AudioPipeline()
text_pipeline = TextPipeline()
fuser = LateFuser()
detector = AnomalyDetector()


@app.get("/health")
def health():
    return {"status": "ok", "version": app.version}


@app.post("/analyze/video", response_model=ModalityScore, tags=["Analysis"])
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: Annotated[str, Form()] = None,
):
    """Recebe um vídeo, envia ao Blob Storage e retorna o score de risco."""
    session_id = session_id or str(uuid.uuid4())
    local_path = UPLOAD_DIR / f"{session_id}_{file.filename}"

    with open(local_path, "wb") as f:
        f.write(await file.read())

    background_tasks.add_task(
        upload_file,
        local_path,
        os.environ.get("AZURE_STORAGE_CONTAINER_VIDEO", "tech4-video"),
    )

    result = video_pipeline.run(str(local_path), session_id=session_id)
    return result


@app.post("/analyze/audio", response_model=ModalityScore, tags=["Analysis"])
async def analyze_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: Annotated[str, Form()] = None,
):
    """Recebe um áudio, transcreve e retorna o score de risco."""
    session_id = session_id or str(uuid.uuid4())
    local_path = UPLOAD_DIR / f"{session_id}_{file.filename}"

    with open(local_path, "wb") as f:
        f.write(await file.read())

    background_tasks.add_task(
        upload_file,
        local_path,
        os.environ.get("AZURE_STORAGE_CONTAINER_AUDIO", "tech4-audio"),
    )

    result = audio_pipeline.run(str(local_path), session_id=session_id)
    return result


@app.post("/analyze/text", response_model=ModalityScore, tags=["Analysis"])
async def analyze_text(
    text: Annotated[str, Form(...)],
    session_id: Annotated[str, Form()] = None,
):
    """Analisa texto clínico (laudo, transcrição manual) e retorna o score de risco."""
    session_id = session_id or str(uuid.uuid4())
    result = text_pipeline.run(text, session_id=session_id)
    return result


@app.post("/analyze/fuse", response_model=FusionResult, tags=["Analysis"])
async def fuse_scores(scores: list[ModalityScore]):
    """Recebe scores de múltiplas modalidades e retorna o resultado fundido + anomalia."""
    if not scores:
        raise HTTPException(status_code=422, detail="Ao menos um score é necessário.")

    fused = fuser.fuse(scores)
    fused = detector.evaluate(fused)
    return fused


@app.post("/analyze/full", response_model=FusionResult, tags=["Analysis"])
async def full_pipeline(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(None),
    audio: UploadFile = File(None),
    text: Annotated[str, Form()] = None,
    session_id: Annotated[str, Form()] = None,
):
    """Pipeline completo: aceita vídeo, áudio e/ou texto e retorna resultado fundido."""
    session_id = session_id or str(uuid.uuid4())
    scores: list[ModalityScore] = []

    if video:
        local_path = UPLOAD_DIR / f"{session_id}_{video.filename}"
        with open(local_path, "wb") as f:
            f.write(await video.read())
        background_tasks.add_task(
            upload_file,
            local_path,
            os.environ.get("AZURE_STORAGE_CONTAINER_VIDEO", "tech4-video"),
        )
        scores.append(video_pipeline.run(str(local_path), session_id=session_id))

    if audio:
        local_path = UPLOAD_DIR / f"{session_id}_{audio.filename}"
        with open(local_path, "wb") as f:
            f.write(await audio.read())
        background_tasks.add_task(
            upload_file,
            local_path,
            os.environ.get("AZURE_STORAGE_CONTAINER_AUDIO", "tech4-audio"),
        )
        scores.append(audio_pipeline.run(str(local_path), session_id=session_id))

    if text:
        scores.append(text_pipeline.run(text, session_id=session_id))

    if not scores:
        raise HTTPException(status_code=422, detail="Envie ao menos uma modalidade.")

    fused = fuser.fuse(scores)
    fused = detector.evaluate(fused)
    return fused
