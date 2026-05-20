"""Script mestre: gera todos os dados sintéticos e valida o pipeline completo.

Execução:
    python data/generate_all.py

O que faz:
  1. Gera vídeos, áudios e textos de exemplo
  2. Roda os três pipelines (sem Azure, sem YOLO)
  3. Funde os scores e verifica a detecção de anomalias
  4. Imprime um relatório no terminal
"""
from __future__ import annotations

import sys
from pathlib import Path

# garante que o raiz do projeto está no sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import generate_synthetic_audio as ga
import generate_synthetic_text as gt
import generate_synthetic_video as gv

print("=" * 60)
print("Passo 1/3 — Gerando dados sintéticos")
print("=" * 60)

ga.generate_normal()
ga.generate_anxiety()
ga.generate_depression()
ga.generate_trauma_pauses()

gt_module_samples = gt.SAMPLES
for filename, content in gt_module_samples.items():
    path = gt.OUT_DIR / filename
    path.write_text(content, encoding="utf-8")
    print(f"Gerado: {filename}")

n = gv.FPS * gv.DURATION_S
gv.write_video(gv.OUT_DIR / "normal_01.mp4", gv.normal_frames, n)
gv.write_video(gv.OUT_DIR / "bleeding_01.mp4", gv.bleeding_frames, n)
gv.write_video(gv.OUT_DIR / "mixed_01.mp4", gv.mixed_frames, n)

print()
print("=" * 60)
print("Passo 2/3 — Validando pipeline (sem Azure, sem YOLO)")
print("=" * 60)

from anomaly.detector import AnomalyDetector
from audio.pipeline import AudioPipeline
from fusion.fuser import LateFuser
from text.pipeline import TextPipeline
from video.pipeline import VideoPipeline

audio_pipeline = AudioPipeline()
text_pipeline = TextPipeline()
video_pipeline = VideoPipeline()
fuser = LateFuser()
detector = AnomalyDetector()

TEST_CASES = [
    {
        "name": "Caso normal",
        "audio": "normal_01.wav",
        "text": "laudo_normal.txt",
        "video": "normal_01.mp4",
    },
    {
        "name": "Hemorragia + ansiedade (ALTO RISCO)",
        "audio": "anxiety_01.wav",
        "text": "laudo_hemorragia.txt",
        "video": "bleeding_01.mp4",
    },
    {
        "name": "Violência doméstica (CRÍTICO)",
        "audio": "trauma_pauses_01.wav",
        "text": "laudo_violencia.txt",
        "video": "mixed_01.mp4",
    },
    {
        "name": "Depressão pós-parto",
        "audio": "depression_01.wav",
        "text": "laudo_depressao_pp.txt",
        "video": "normal_01.mp4",
    },
]

audio_dir = Path("data/samples/audio")
text_dir = Path("data/samples/text")
video_dir = Path("data/samples/video")

print()
print("=" * 60)
print("Passo 3/3 — Resultados")
print("=" * 60)

for case in TEST_CASES:
    print(f"\n>>> {case['name']}")

    audio_score = audio_pipeline.run(str(audio_dir / case["audio"]), session_id="test")
    text_content = (text_dir / case["text"]).read_text(encoding="utf-8")
    text_score = text_pipeline.run(text_content, session_id="test")
    video_score = video_pipeline.run(str(video_dir / case["video"]), session_id="test")

    fused = fuser.fuse([video_score, audio_score, text_score])
    result = detector.evaluate(fused)

    print(f"    Vídeo:    {video_score.score:.3f} ({video_score.risk_level.value})")
    print(f"    Áudio:    {audio_score.score:.3f} ({audio_score.risk_level.value})")
    print(f"    Texto:    {text_score.score:.3f} ({text_score.risk_level.value})")
    print(f"    FUSÃO:    {result.fused_score:.3f} ({result.risk_level.value})")
    print(f"    Anomalia: {'SIM' if result.is_anomaly else 'não'}")
    print(f"    Alerta:   {'SIM' if result.alert_triggered else 'não'}")

    if audio_score.evidences:
        print(f"    Evidências áudio: {[e.type for e in audio_score.evidences]}")
    if text_score.evidences:
        print(f"    Evidências texto: {[e.type for e in text_score.evidences]}")

print()
print("Validação concluída. Alertas logados em data/alerts.jsonl")
