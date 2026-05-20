"""Gera vídeos sintéticos MP4 para testar o pipeline YOLOv8.

Sem YOLO treinado, os vídeos simulam frames coloridos que disparam o
pipeline completo (o detector retorna score de anomalia via mock).
Com o modelo treinado, use esses vídeos como base e adicione bounding boxes
reais nos frames de sangramento.

Execução:
    python data/generate_synthetic_video.py

Saída:
    data/samples/video/normal_01.mp4          → sem anomalia (frames verdes)
    data/samples/video/bleeding_01.mp4        → simula sangramento (frames vermelhos)
    data/samples/video/mixed_01.mp4           → início normal, depois sangramento
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).parent / "samples" / "video"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FPS = 30
DURATION_S = 10
WIDTH, HEIGHT = 640, 480


def write_video(path: Path, frame_generator, n_frames: int) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, FPS, (WIDTH, HEIGHT))
    for frame in frame_generator(n_frames):
        writer.write(frame)
    writer.release()
    print(f"Gerado: {path.name}  ({n_frames} frames, {n_frames // FPS}s)")


def normal_frames(n: int):
    """Frames verdes com leve ruído — simula tecido saudável."""
    rng = np.random.default_rng(0)
    for i in range(n):
        frame = np.full((HEIGHT, WIDTH, 3), (30, 120, 30), dtype=np.uint8)
        noise = rng.integers(-10, 10, (HEIGHT, WIDTH, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # texto de timestamp no frame
        cv2.putText(frame, f"NORMAL  t={i/FPS:.1f}s", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 200), 1)
        yield frame


def bleeding_frames(n: int):
    """Frames com mancha vermelha crescente — simula sangramento anômalo."""
    rng = np.random.default_rng(1)
    for i in range(n):
        frame = np.full((HEIGHT, WIDTH, 3), (30, 90, 30), dtype=np.uint8)
        noise = rng.integers(-8, 8, (HEIGHT, WIDTH, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # mancha vermelha que cresce com o tempo
        radius = int(20 + (i / n) * 120)
        center = (WIDTH // 2, HEIGHT // 2)
        cv2.circle(frame, center, radius, (0, 0, 200), -1)   # BGR: vermelho intenso
        cv2.circle(frame, center, radius + 5, (0, 0, 120), 2)  # borda escura

        cv2.putText(frame, f"BLEEDING  t={i/FPS:.1f}s  r={radius}px", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 1)
        yield frame


def mixed_frames(n: int):
    """Primeiros 5s normais, depois 5s com sangramento."""
    switch = n // 2
    rng = np.random.default_rng(2)
    for i in range(n):
        if i < switch:
            frame = np.full((HEIGHT, WIDTH, 3), (30, 120, 30), dtype=np.uint8)
            label = f"NORMAL  t={i/FPS:.1f}s"
            color = (200, 255, 200)
        else:
            frame = np.full((HEIGHT, WIDTH, 3), (20, 60, 20), dtype=np.uint8)
            progress = (i - switch) / switch
            radius = int(15 + progress * 100)
            cv2.circle(frame, (WIDTH // 2, HEIGHT // 2), radius, (0, 0, 200), -1)
            label = f"BLEEDING  t={i/FPS:.1f}s"
            color = (0, 80, 255)

        noise = rng.integers(-8, 8, (HEIGHT, WIDTH, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        yield frame


if __name__ == "__main__":
    n = FPS * DURATION_S
    write_video(OUT_DIR / "normal_01.mp4", normal_frames, n)
    write_video(OUT_DIR / "bleeding_01.mp4", bleeding_frames, n)
    write_video(OUT_DIR / "mixed_01.mp4", mixed_frames, n)
    print(f"\nArquivos salvos em: {OUT_DIR.resolve()}")
