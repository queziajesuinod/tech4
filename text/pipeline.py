"""Pipeline de NLP para análise de laudos e textos clínicos."""
from __future__ import annotations

import os
import time

from docs.contract import Evidence, Modality, ModalityScore

try:
    from cloud.language import analyze_sentiment, extract_health_entities
    _AZURE_LANGUAGE_AVAILABLE = bool(os.environ.get("AZURE_LANGUAGE_KEY"))
except ImportError:
    _AZURE_LANGUAGE_AVAILABLE = False


# Categorias de entidades de saúde que elevam o risco
HIGH_RISK_HEALTH_CATEGORIES = {
    "Diagnosis",
    "SymptomOrSign",
    "MedicationName",
    "TreatmentName",
}

# Entidades específicas que indicam risco materno/ginecológico
RISK_ENTITIES = {
    "hemorragia", "sangramento", "aborto", "eclâmpsia", "pré-eclâmpsia",
    "depressão pós-parto", "psicose puerperal", "violência", "abuso",
    "automutilação", "suicídio", "ansiedade grave", "trauma",
}


class TextPipeline:
    def run(self, text: str, session_id: str | None = None) -> ModalityScore:
        t0 = time.perf_counter()
        evidences: list[Evidence] = []
        scores: list[float] = []

        # 1. Análise de sentimento
        if _AZURE_LANGUAGE_AVAILABLE:
            sentiment_score, s_evidences = self._sentiment(text)
            scores.append(sentiment_score)
            evidences.extend(s_evidences)

            health_score, h_evidences = self._health_entities(text)
            scores.append(health_score)
            evidences.extend(h_evidences)

        # 2. Regras baseadas em keywords (sempre ativas, sem dependência de API)
        keyword_score, k_evidences = self._keyword_rules(text)
        scores.append(keyword_score)
        evidences.extend(k_evidences)

        final_score = min(float(sum(scores) / max(len(scores), 1)), 1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        return ModalityScore.build(
            modality=Modality.TEXT,
            score=final_score,
            evidences=evidences,
            session_id=session_id,
            model_version="azure-language+rules-v1.0",
            processing_time_ms=round(elapsed_ms, 1),
        )

    def _sentiment(self, text: str) -> tuple[float, list[Evidence]]:
        result = analyze_sentiment(text)
        neg = result.get("negative", 0.0)
        evidences = []
        if neg > 0.4:
            evidences.append(Evidence(
                type="negative_text_sentiment",
                confidence=round(neg, 4),
                description=f"Texto com sentimento predominantemente negativo ({neg:.0%})",
            ))
        return neg, evidences

    def _health_entities(self, text: str) -> tuple[float, list[Evidence]]:
        entities = extract_health_entities(text)
        evidences = []
        risk_sum = 0.0

        for ent in entities:
            name_lower = ent["text"].lower()
            cat = ent.get("category", "")
            conf = ent.get("confidence", 0.5)

            if any(r in name_lower for r in RISK_ENTITIES):
                risk_sum += conf
                evidences.append(Evidence(
                    type="risk_health_entity",
                    confidence=round(conf, 4),
                    description=f"Entidade de risco detectada: '{ent['text']}' (categoria: {cat})",
                ))

        score = min(risk_sum / 3, 1.0)
        return score, evidences

    def _keyword_rules(self, text: str) -> tuple[float, list[Evidence]]:
        text_lower = text.lower()
        evidences = []
        risk_sum = 0.0

        rule_groups = {
            "maternal_risk": {
                "keywords": [
                    "hemorragia", "sangramento excessivo", "placenta prévia",
                    "descolamento", "ruptura uterina", "pré-eclâmpsia", "eclâmpsia",
                ],
                "weight": 0.9,
                "description": "Indicador de risco materno grave no laudo",
            },
            "mental_health_risk": {
                "keywords": [
                    "depressão pós-parto", "psicose puerperal", "ideação suicida",
                    "automutilação", "dissociação", "flashback",
                ],
                "weight": 0.85,
                "description": "Indicador de risco em saúde mental no texto",
            },
            "violence_risk": {
                "keywords": [
                    "violência doméstica", "violência sexual", "abuso físico",
                    "lesão por agressão", "hematoma suspeito", "fratura suspeita",
                ],
                "weight": 0.95,
                "description": "Indicador de violência doméstica/abuso no laudo",
            },
            "gynecological_risk": {
                "keywords": [
                    "câncer", "carcinoma", "tumor maligno", "neoplasia",
                    "endometriose grave", "síndrome de ovário policístico grave",
                ],
                "weight": 0.8,
                "description": "Indicador de risco ginecológico grave",
            },
        }

        for group_name, config in rule_groups.items():
            matches = [kw for kw in config["keywords"] if kw in text_lower]
            if matches:
                conf = min(len(matches) / max(len(config["keywords"]) * 0.5, 1), 1.0)
                risk_sum += conf * config["weight"]
                evidences.append(Evidence(
                    type=group_name,
                    confidence=round(conf, 4),
                    description=f"{config['description']}: {', '.join(matches)}",
                ))

        score = min(risk_sum / max(len(evidences), 1), 1.0) if evidences else 0.0
        return score, evidences
