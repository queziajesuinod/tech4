"""Pipeline de análise de áudio: transcrição, prosódia e classificação de risco."""
from __future__ import annotations

import os
import time
from pathlib import Path

from docs.contract import Evidence, Modality, ModalityScore

try:
    import librosa
    import numpy as np
    _LIBROSA_AVAILABLE = True
except ImportError:
    _LIBROSA_AVAILABLE = False

try:
    from cloud.speech import transcribe as azure_transcribe
    _AZURE_SPEECH_AVAILABLE = bool(os.environ.get("AZURE_SPEECH_KEY"))
except ImportError:
    _AZURE_SPEECH_AVAILABLE = False

try:
    from cloud.language import analyze_sentiment
    _AZURE_LANGUAGE_AVAILABLE = bool(os.environ.get("AZURE_LANGUAGE_KEY"))
except ImportError:
    _AZURE_LANGUAGE_AVAILABLE = False


class AudioPipeline:
    def run(self, audio_path: str, session_id: str | None = None) -> ModalityScore:
        t0 = time.perf_counter()
        path = Path(audio_path)
        evidences: list[Evidence] = []
        scores: list[float] = []

        # 1. Prosódia (librosa)
        if _LIBROSA_AVAILABLE:
            prosody_score, prosody_evidences = self._analyze_prosody(str(path))
            scores.append(prosody_score)
            evidences.extend(prosody_evidences)

        # 2. Transcrição (Azure Speech)
        transcript_text = ""
        if _AZURE_SPEECH_AVAILABLE:
            transcript = azure_transcribe(str(path))
            transcript_text = transcript.get("text", "")

        # 3. Sentimento (Azure AI Language)
        if transcript_text and _AZURE_LANGUAGE_AVAILABLE:
            sentiment_score, sentiment_evidences = self._analyze_sentiment(transcript_text)
            scores.append(sentiment_score)
            evidences.extend(sentiment_evidences)

        # 4. Classificação de padrões clínicos (regras sobre transcrição)
        if transcript_text:
            pattern_score, pattern_evidences = self._classify_clinical_patterns(transcript_text)
            scores.append(pattern_score)
            evidences.extend(pattern_evidences)

        final_score = float(sum(scores) / max(len(scores), 1))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ModalityScore.build(
            modality=Modality.AUDIO,
            score=min(final_score, 1.0),
            evidences=evidences,
            session_id=session_id,
            file_name=path.name,
            model_version="azure-speech+librosa-v1.0",
            processing_time_ms=round(elapsed_ms, 1),
        )

    def _analyze_prosody(self, audio_path: str) -> tuple[float, list[Evidence]]:
        """Extrai features prosódicas com librosa e calcula score de risco."""
        import librosa
        import numpy as np

        y, sr = librosa.load(audio_path, sr=None, mono=True)
        evidences: list[Evidence] = []
        risk_signals: list[float] = []

        # Pitch variability
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7")
        )
        voiced_f0 = f0[voiced_flag] if voiced_flag is not None else np.array([])
        pitch_std = float(np.std(voiced_f0)) if len(voiced_f0) > 1 else 0.0

        # Alta variação de pitch → sinal de ansiedade/agitação
        if pitch_std > 50:
            conf = min(pitch_std / 200, 1.0)
            risk_signals.append(conf * 0.6)
            evidences.append(Evidence(
                type="high_pitch_variability",
                confidence=round(conf, 4),
                description=f"Alta variabilidade de pitch (σ={pitch_std:.1f} Hz) — possível ansiedade",
            ))

        # Taxa de fala (palavras por minuto via onsets)
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
        duration_s = librosa.get_duration(y=y, sr=sr)
        speech_rate = len(onsets) / max(duration_s / 60, 1e-9)

        # Fala muito lenta → possível depressão
        if speech_rate < 80:
            conf = min((80 - speech_rate) / 80, 1.0)
            risk_signals.append(conf * 0.7)
            evidences.append(Evidence(
                type="slow_speech_rate",
                confidence=round(conf, 4),
                description=f"Taxa de fala baixa ({speech_rate:.0f} onsets/min) — possível depressão",
            ))

        # Energia RMS (voz baixa/apagada)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        if rms < 0.02:
            conf = min((0.02 - rms) / 0.02, 1.0)
            risk_signals.append(conf * 0.5)
            evidences.append(Evidence(
                type="low_vocal_energy",
                confidence=round(conf, 4),
                description=f"Energia vocal baixa (RMS={rms:.4f}) — possível abatimento",
            ))

        # Pausas longas (silêncio)
        intervals = librosa.effects.split(y, top_db=30)
        if len(intervals) > 1:
            pause_durations = [
                (intervals[i + 1][0] - intervals[i][1]) / sr
                for i in range(len(intervals) - 1)
            ]
            long_pauses = [p for p in pause_durations if p > 2.0]
            if long_pauses:
                conf = min(len(long_pauses) / 5, 1.0)
                risk_signals.append(conf * 0.6)
                evidences.append(Evidence(
                    type="long_pauses",
                    confidence=round(conf, 4),
                    description=f"{len(long_pauses)} pausa(s) > 2s detectada(s) — possível hesitação/trauma",
                ))

        score = float(sum(risk_signals) / max(len(risk_signals), 1)) if risk_signals else 0.0
        return min(score, 1.0), evidences

    def _analyze_sentiment(self, text: str) -> tuple[float, list[Evidence]]:
        """Converte análise de sentimento Azure em score de risco."""
        result = analyze_sentiment(text)
        negative_score = result.get("negative", 0.0)
        evidences = []

        if negative_score > 0.5:
            evidences.append(Evidence(
                type="negative_sentiment",
                confidence=round(negative_score, 4),
                description=f"Sentimento predominantemente negativo ({negative_score:.0%})",
            ))

        return negative_score, evidences

    def _classify_clinical_patterns(self, text: str) -> tuple[float, list[Evidence]]:
        """Detecta padrões clínicos por keywords na transcrição."""
        text_lower = text.lower()
        evidences: list[Evidence] = []
        risk_sum = 0.0

        patterns = {
            "anxiety_keywords": {
                "keywords": ["ansiedade", "nervosa", "preocupada", "medo", "pânico", "agitada"],
                "weight": 0.6,
                "type": "anxiety_pattern",
                "description": "Palavras-chave de ansiedade na transcrição",
            },
            "depression_keywords": {
                "keywords": ["triste", "sem energia", "não consigo", "sem vontade", "chorar", "desesperança"],
                "weight": 0.7,
                "type": "postpartum_depression_marker",
                "description": "Marcadores de depressão/depressão pós-parto na transcrição",
            },
            "violence_keywords": {
                "keywords": ["bate", "agride", "machuca", "ameaça", "medo dele", "medo dela", "não posso sair"],
                "weight": 0.9,
                "type": "domestic_violence_indicator",
                "description": "Indicadores de violência doméstica na transcrição",
            },
            "trauma_keywords": {
                "keywords": ["trauma", "abuso", "assédio", "violação", "pesadelo", "flashback"],
                "weight": 0.85,
                "type": "trauma_pattern",
                "description": "Padrão de trauma identificado na transcrição",
            },
        }

        for pattern_name, config in patterns.items():
            matches = [kw for kw in config["keywords"] if kw in text_lower]
            if matches:
                conf = min(len(matches) / len(config["keywords"]) * 1.5, 1.0)
                risk_sum += conf * config["weight"]
                evidences.append(Evidence(
                    type=config["type"],
                    confidence=round(conf, 4),
                    description=f"{config['description']}: {', '.join(matches)}",
                ))

        score = min(risk_sum / max(len(evidences), 1), 1.0) if evidences else 0.0
        return score, evidences
