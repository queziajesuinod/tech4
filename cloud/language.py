"""Integração com Azure AI Language para sentimento e entidades de saúde."""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

try:
    from azure.ai.textanalytics import TextAnalyticsClient
    from azure.core.credentials import AzureKeyCredential
    _LANGUAGE_AVAILABLE = True
except ImportError:
    _LANGUAGE_AVAILABLE = False


def _client():
    endpoint = os.environ.get("AZURE_LANGUAGE_ENDPOINT", "")
    key = os.environ.get("AZURE_LANGUAGE_KEY", "")
    if not endpoint or not key:
        raise EnvironmentError(
            "AZURE_LANGUAGE_ENDPOINT e AZURE_LANGUAGE_KEY não configuradas."
        )
    return TextAnalyticsClient(endpoint=endpoint, credential=AzureKeyCredential(key))


def analyze_sentiment(text: str, language: str = "pt") -> dict:
    """Analisa sentimento. Retorna neutro com aviso se Azure não configurado."""
    if not _LANGUAGE_AVAILABLE:
        logger.warning("azure-ai-textanalytics não instalado.")
        return {"overall": "neutral", "positive": 0.0, "neutral": 1.0, "negative": 0.0, "sentences": []}

    try:
        client = _client()
    except EnvironmentError as e:
        logger.warning("%s", e)
        return {"overall": "neutral", "positive": 0.0, "neutral": 1.0, "negative": 0.0, "sentences": []}

    docs = [{"id": "1", "language": language, "text": text}]
    response = client.analyze_sentiment(docs, show_opinion_mining=True)
    result = response[0]

    if result.is_error:
        raise RuntimeError(f"Azure Language error: {result.error}")

    sentences = [
        {
            "text": s.text,
            "sentiment": s.sentiment,
            "positive": s.confidence_scores.positive,
            "neutral": s.confidence_scores.neutral,
            "negative": s.confidence_scores.negative,
        }
        for s in result.sentences
    ]

    return {
        "overall": result.sentiment,
        "positive": result.confidence_scores.positive,
        "neutral": result.confidence_scores.neutral,
        "negative": result.confidence_scores.negative,
        "sentences": sentences,
    }


def extract_health_entities(text: str, language: str = "pt") -> list[dict]:
    """Extrai entidades de saúde. Retorna lista vazia se Azure não configurado."""
    if not _LANGUAGE_AVAILABLE:
        return []

    try:
        client = _client()
    except EnvironmentError as e:
        logger.warning("%s", e)
        return []

    docs = [text]
    poller = client.begin_analyze_healthcare_entities(docs, language=language)
    result = list(poller.result())

    entities = []
    for doc in result:
        if not doc.is_error:
            for entity in doc.entities:
                entities.append({
                    "text": entity.text,
                    "category": entity.category,
                    "subcategory": entity.subcategory,
                    "confidence": entity.confidence_score,
                    "normalized_text": entity.normalized_text,
                })
    return entities
