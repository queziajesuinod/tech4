"""Detecção de anomalias com Isolation Forest + regras de limiar."""
from __future__ import annotations

import json
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import requests
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

from docs.contract import FusionResult, Modality, RiskLevel

MODEL_PATH = Path(__file__).parent / "isolation_forest.pkl"

# Score consolidado acima desse limiar sempre dispara alerta, independente do IF
HARD_THRESHOLD = float(os.environ.get("ALERT_SCORE_THRESHOLD", "0.75"))

# Regras de limiar por modalidade (score individual)
MODALITY_THRESHOLDS: dict[Modality, float] = {
    Modality.VIDEO: 0.70,
    Modality.AUDIO: 0.65,
    Modality.TEXT: 0.60,
}


class AnomalyDetector:
    def __init__(self) -> None:
        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                self._model: IsolationForest = pickle.load(f)
        else:
            # Modelo não treinado ainda — usa apenas regras de limiar
            self._model = None

    def evaluate(self, result: FusionResult) -> FusionResult:
        """Avalia se o FusionResult é uma anomalia e atualiza os flags."""
        features = self._extract_features(result)

        is_anomaly_if = False
        if self._model is not None:
            pred = self._model.predict([features])[0]
            is_anomaly_if = pred == -1  # IsolationForest: -1 = anomalia

        is_anomaly_threshold = self._apply_threshold_rules(result)

        result.is_anomaly = is_anomaly_if or is_anomaly_threshold
        result.alert_triggered = result.is_anomaly or result.risk_level in (
            RiskLevel.HIGH, RiskLevel.CRITICAL
        )

        if result.alert_triggered:
            self._dispatch_alert(result)

        return result

    def train(self, historical_results: list[FusionResult]) -> None:
        """Treina o modelo Isolation Forest com resultados históricos."""
        if not historical_results:
            return

        X = np.array([self._extract_features(r) for r in historical_results])
        model = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X)
        self._model = model

        MODEL_PATH.parent.mkdir(exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)

    def _extract_features(self, result: FusionResult) -> list[float]:
        """Extrai vetor de features do FusionResult para o modelo."""
        score_map = {s.modality: s.score for s in result.modality_scores}
        n_evidences_total = sum(len(s.evidences) for s in result.modality_scores)

        max_evidence_confidence = 0.0
        for s in result.modality_scores:
            for e in s.evidences:
                if e.confidence > max_evidence_confidence:
                    max_evidence_confidence = e.confidence

        return [
            result.fused_score,
            score_map.get(Modality.VIDEO, 0.0),
            score_map.get(Modality.AUDIO, 0.0),
            score_map.get(Modality.TEXT, 0.0),
            float(n_evidences_total),
            max_evidence_confidence,
            float(len(result.modality_scores)),
        ]

    def _apply_threshold_rules(self, result: FusionResult) -> bool:
        """Regras determinísticas de limiar sobre scores individuais."""
        if result.fused_score >= HARD_THRESHOLD:
            return True

        for score in result.modality_scores:
            threshold = MODALITY_THRESHOLDS.get(score.modality, 0.75)
            if score.score >= threshold:
                return True

        # Regra: evidência de violência doméstica em qualquer modalidade
        for score in result.modality_scores:
            for ev in score.evidences:
                if ev.type in ("domestic_violence_indicator", "violence_risk") and ev.confidence > 0.5:
                    return True

        return False

    def _dispatch_alert(self, result: FusionResult) -> None:
        """Envia alerta via webhook e/ou e-mail (simulado em dev)."""
        alert_payload = {
            "session_id": result.session_id,
            "fused_score": result.fused_score,
            "risk_level": result.risk_level.value,
            "is_anomaly": result.is_anomaly,
            "timestamp": result.timestamp.isoformat(),
            "top_evidences": [
                {
                    "modality": s.modality.value,
                    "type": e.type,
                    "confidence": e.confidence,
                    "description": e.description,
                }
                for s in result.modality_scores
                for e in s.evidences
                if e.confidence > 0.5
            ][:5],
        }

        webhook_url = os.environ.get("ALERT_WEBHOOK_URL")
        if webhook_url:
            try:
                requests.post(webhook_url, json=alert_payload, timeout=5)
                logger.info("Alerta enviado para webhook: %s", webhook_url)
            except Exception as exc:
                logger.warning("Falha ao enviar alerta para webhook (%s): %s", webhook_url, exc)

        # Log local do alerta
        log_path = Path("data/alerts.jsonl")
        log_path.parent.mkdir(exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(alert_payload, ensure_ascii=False) + "\n")
