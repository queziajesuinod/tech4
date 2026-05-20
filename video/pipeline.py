"""Pipeline de análise de vídeo com YOLOv8 para detecção de sangramento anômalo."""
from __future__ import annotations

import time
from pathlib import Path

import cv2

from docs.contract import Evidence, Modality, ModalityScore

try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

MODEL_PATH = Path(__file__).parent / "weights" / "best.pt"
FALLBACK_MODEL = "yolov8n.pt"

BLEEDING_CLASS_ID = 0
DISCOMFORT_CLASS_ID = 1

CONFIDENCE_THRESHOLD = 0.45
BLEEDING_WEIGHT = 1.0
DISCOMFORT_WEIGHT = 0.5


class VideoPipeline:
    def __init__(self) -> None:
        if not _YOLO_AVAILABLE:
            self._model = None
            return

        model_path = str(MODEL_PATH) if MODEL_PATH.exists() else FALLBACK_MODEL
        self._model = YOLO(model_path)

    def run(self, video_path: str, session_id: str | None = None) -> ModalityScore:
        t0 = time.perf_counter()
        path = Path(video_path)

        if self._model is None:
            return self._mock_result(session_id, path)

        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        evidences: list[Evidence] = []
        frame_scores: list[float] = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # analisa 1 a cada 5 frames para velocidade
            if frame_idx % 5 == 0:
                results = self._model(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
                for det in results[0].boxes:
                    cls = int(det.cls[0])
                    conf = float(det.conf[0])
                    bbox = det.xyxy[0].tolist()
                    ts_ms = (frame_idx / fps) * 1000

                    if cls == BLEEDING_CLASS_ID:
                        frame_scores.append(conf * BLEEDING_WEIGHT)
                        evidences.append(Evidence(
                            type="anomalous_bleeding",
                            confidence=round(conf, 4),
                            description="Sangramento anômalo detectado",
                            frame=frame_idx,
                            timestamp_ms=round(ts_ms, 1),
                            bbox=[round(v, 1) for v in bbox],
                        ))
                    elif cls == DISCOMFORT_CLASS_ID:
                        frame_scores.append(conf * DISCOMFORT_WEIGHT)
                        evidences.append(Evidence(
                            type="nonverbal_discomfort",
                            confidence=round(conf, 4),
                            description="Sinal não-verbal de desconforto detectado",
                            frame=frame_idx,
                            timestamp_ms=round(ts_ms, 1),
                            bbox=[round(v, 1) for v in bbox],
                        ))

            frame_idx += 1

        cap.release()

        score = min(float(sum(frame_scores) / max(len(frame_scores), 1)), 1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ModalityScore.build(
            modality=Modality.VIDEO,
            score=score,
            evidences=evidences,
            session_id=session_id,
            file_name=path.name,
            model_version="yolov8-ft-v1.0" if MODEL_PATH.exists() else "yolov8n-pretrained",
            processing_time_ms=round(elapsed_ms, 1),
        )

    def _mock_result(self, session_id: str | None, path: Path) -> ModalityScore:
        """Retorna resultado simulado quando YOLO não está disponível (dev sem GPU)."""
        return ModalityScore.build(
            modality=Modality.VIDEO,
            score=0.0,
            evidences=[],
            session_id=session_id,
            file_name=path.name,
            model_version="mock",
            processing_time_ms=0.0,
        )
