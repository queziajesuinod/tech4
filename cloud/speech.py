"""Integração com Azure Speech-to-Text para transcrição de áudio."""
from __future__ import annotations

import json
import logging
import os
import time

logger = logging.getLogger(__name__)

try:
    import azure.cognitiveservices.speech as speechsdk
    _SPEECH_AVAILABLE = True
except ImportError:
    _SPEECH_AVAILABLE = False


def transcribe(audio_path: str, language: str = "pt-BR") -> dict:
    """Transcreve um arquivo de áudio usando Azure Speech-to-Text.

    Returns:
        dict com keys: text (str), words (list[dict]), duration_ms (float).
        Retorna dict vazio se Azure não configurado.
    """
    if not _SPEECH_AVAILABLE:
        logger.warning("azure-cognitiveservices-speech não instalado — transcrição indisponível.")
        return {"text": "", "words": [], "duration_ms": 0.0}

    key = os.environ.get("AZURE_SPEECH_KEY", "")
    region = os.environ.get("AZURE_SPEECH_REGION", "brazilsouth")
    if not key:
        logger.warning("AZURE_SPEECH_KEY não configurada — transcrição indisponível.")
        return {"text": "", "words": [], "duration_ms": 0.0}

    speech_config = speechsdk.SpeechConfig(subscription=key, region=region)
    speech_config.speech_recognition_language = language
    speech_config.request_word_level_timestamps()
    speech_config.output_format = speechsdk.OutputFormat.Detailed

    audio_config = speechsdk.AudioConfig(filename=audio_path)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    results: list = []
    done = False

    def on_result(evt) -> None:
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
            results.append(evt.result)

    def on_stop(evt) -> None:
        nonlocal done
        done = True

    recognizer.recognized.connect(on_result)
    recognizer.session_stopped.connect(on_stop)
    recognizer.canceled.connect(on_stop)

    recognizer.start_continuous_recognition()
    while not done:
        time.sleep(0.1)
    recognizer.stop_continuous_recognition()

    full_text = " ".join(r.text for r in results)
    words: list[dict] = []
    for r in results:
        parsed = json.loads(r.json)
        for best in parsed.get("NBest", [])[:1]:
            for w in best.get("Words", []):
                words.append({
                    "word": w["Word"],
                    "offset_ms": w["Offset"] / 10_000,
                    "duration_ms": w["Duration"] / 10_000,
                })

    total_ms = sum(w["duration_ms"] for w in words) if words else 0.0
    return {"text": full_text, "words": words, "duration_ms": total_ms}
