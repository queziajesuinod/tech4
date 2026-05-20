"""Gera arquivos WAV sintéticos que disparam as features de risco do pipeline de áudio.

Execução:
    python data/generate_synthetic_audio.py

Saída:
    data/samples/audio/normal_01.wav          → score baixo
    data/samples/audio/anxiety_01.wav         → alta variabilidade de pitch
    data/samples/audio/depression_01.wav      → fala lenta + energia baixa
    data/samples/audio/trauma_pauses_01.wav   → pausas longas
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

OUT_DIR = Path(__file__).parent / "samples" / "audio"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SR = 16_000  # taxa de amostragem


def sine(freq: float, duration_s: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.linspace(0, duration_s, int(SR * duration_s), endpoint=False)
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(duration_s: float) -> np.ndarray:
    return np.zeros(int(SR * duration_s), dtype=np.float32)


def noise(duration_s: float, amplitude: float = 0.005) -> np.ndarray:
    return (amplitude * np.random.randn(int(SR * duration_s))).astype(np.float32)


# ── 1. Normal ─────────────────────────────────────────────────────────────────
def generate_normal() -> None:
    """Voz estável, pitch constante ~200 Hz, energia moderada."""
    segments = []
    for _ in range(6):
        segments.append(sine(200, 1.5, amplitude=0.25))
        segments.append(silence(0.3))
    audio = np.concatenate(segments)
    sf.write(OUT_DIR / "normal_01.wav", audio, SR)
    print("Gerado: normal_01.wav")


# ── 2. Ansiedade (alta variabilidade de pitch) ────────────────────────────────
def generate_anxiety() -> None:
    """Pitch oscila muito: 150 Hz → 400 Hz → 100 Hz → 350 Hz (σ > 50 Hz)."""
    rng = np.random.default_rng(42)
    segments = []
    freqs = [150, 400, 100, 350, 180, 420, 90, 300]
    for freq in freqs:
        # leve modulação de frequência para parecer fala real
        jitter = rng.uniform(-20, 20)
        segments.append(sine(freq + jitter, 0.8, amplitude=0.3))
        segments.append(noise(0.1))
    audio = np.concatenate(segments)
    sf.write(OUT_DIR / "anxiety_01.wav", audio, SR)
    print("Gerado: anxiety_01.wav")


# ── 3. Depressão pós-parto (fala lenta + energia baixa) ───────────────────────
def generate_depression() -> None:
    """Poucas sílabas (< 80 onsets/min), RMS < 0.02, silêncios longos."""
    segments = []
    # apenas 4 segmentos de fala em 30s → taxa de onset muito baixa
    for _ in range(4):
        segments.append(sine(180, 1.0, amplitude=0.01))   # energia propositalmente baixa
        segments.append(silence(6.0))                      # pausas de 6s entre segmentos
    audio = np.concatenate(segments)
    sf.write(OUT_DIR / "depression_01.wav", audio, SR)
    print("Gerado: depression_01.wav")


# ── 4. Trauma / hesitação (pausas longas repetidas) ──────────────────────────
def generate_trauma_pauses() -> None:
    """3 pausas de > 2s intercaladas com fala: dispara regra de long_pauses."""
    segments = []
    for i in range(4):
        freq = 190 + i * 15
        segments.append(sine(freq, 2.0, amplitude=0.28))
        if i < 3:
            segments.append(silence(3.0))   # pausa de 3s — acima do limiar de 2s
    audio = np.concatenate(segments)
    sf.write(OUT_DIR / "trauma_pauses_01.wav", audio, SR)
    print("Gerado: trauma_pauses_01.wav")


if __name__ == "__main__":
    generate_normal()
    generate_anxiety()
    generate_depression()
    generate_trauma_pauses()
    print(f"\nArquivos salvos em: {OUT_DIR.resolve()}")
