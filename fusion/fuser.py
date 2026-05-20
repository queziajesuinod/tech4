"""Late fusion: combina scores de múltiplas modalidades em um score consolidado."""
from __future__ import annotations

from docs.contract import FusionResult, Modality, ModalityScore, _risk_from_score

# Pesos por modalidade (somam 1.0)
MODALITY_WEIGHTS: dict[Modality, float] = {
    Modality.VIDEO: 0.45,
    Modality.AUDIO: 0.35,
    Modality.TEXT: 0.20,
}


class LateFuser:
    def fuse(self, scores: list[ModalityScore]) -> FusionResult:
        """Combina scores via média ponderada pelos pesos de modalidade.

        Quando uma modalidade está ausente, redistribui seu peso proporcionalmente
        entre as modalidades presentes.
        """
        if not scores:
            raise ValueError("Ao menos um ModalityScore é necessário para fusão.")

        session_id = scores[0].session_id
        present_modalities = {s.modality for s in scores}

        # Redistribui pesos das modalidades ausentes
        total_weight = sum(MODALITY_WEIGHTS[m] for m in present_modalities)
        normalized_weights = {
            m: MODALITY_WEIGHTS[m] / total_weight
            for m in present_modalities
        }

        # Mapa score por modalidade (última wins se duplicado)
        score_map = {s.modality: s.score for s in scores}

        fused_score = sum(
            score_map[m] * normalized_weights[m]
            for m in present_modalities
        )
        fused_score = round(min(fused_score, 1.0), 4)

        return FusionResult(
            session_id=session_id,
            fused_score=fused_score,
            risk_level=_risk_from_score(fused_score),
            modality_scores=scores,
        )
