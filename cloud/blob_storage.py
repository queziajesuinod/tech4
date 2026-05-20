"""Integração com Azure Blob Storage para upload e download de arquivos."""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    from azure.storage.blob import BlobServiceClient, ContentSettings
    _BLOB_AVAILABLE = True
except ImportError:
    _BLOB_AVAILABLE = False


def _client():
    conn_str = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "")
    if not conn_str:
        raise EnvironmentError(
            "AZURE_STORAGE_CONNECTION_STRING não configurada. "
            "Copie .env.example para .env e preencha as credenciais."
        )
    return BlobServiceClient.from_connection_string(conn_str)


def upload_file(local_path: str | Path, container: str, blob_name: str | None = None) -> str:
    """Faz upload de um arquivo local para o Blob Storage.

    Returns:
        URL do blob, ou string vazia se Azure não configurado.
    """
    if not _BLOB_AVAILABLE:
        logger.warning("azure-storage-blob não instalado — upload ignorado.")
        return ""

    local_path = Path(local_path)
    blob_name = blob_name or local_path.name

    ext_to_content_type = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".txt": "text/plain",
        ".json": "application/json",
        ".pdf": "application/pdf",
    }
    content_type = ext_to_content_type.get(local_path.suffix.lower(), "application/octet-stream")

    try:
        client = _client()
        blob_client = client.get_blob_client(container=container, blob=blob_name)
        with open(local_path, "rb") as f:
            blob_client.upload_blob(
                f,
                overwrite=True,
                content_settings=ContentSettings(content_type=content_type),
            )
        logger.info("Upload concluído: %s → %s/%s", local_path.name, container, blob_name)
        return blob_client.url
    except EnvironmentError:
        logger.warning("Azure não configurado — upload de '%s' ignorado.", local_path.name)
        return ""
    except Exception as exc:
        logger.error("Falha no upload para Blob Storage: %s", exc)
        return ""


def download_file(container: str, blob_name: str, dest_path: str | Path) -> Path:
    """Baixa um blob para um caminho local."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    client = _client()
    blob_client = client.get_blob_client(container=container, blob=blob_name)
    with open(dest_path, "wb") as f:
        blob_client.download_blob().readinto(f)

    return dest_path


def list_blobs(container: str, prefix: str = "") -> list[str]:
    """Lista os nomes de todos os blobs em um container."""
    client = _client()
    container_client = client.get_container_client(container)
    return [b.name for b in container_client.list_blobs(name_starts_with=prefix)]
