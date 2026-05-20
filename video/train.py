"""Script de fine-tuning do YOLOv8 para detecção de sangramento anômalo."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def train(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "video/runs",
    name: str = "bleeding_detector",
) -> None:
    """Fine-tuning do YOLOv8 sobre dataset anotado.

    Args:
        data_yaml: Caminho para o arquivo YAML do dataset (formato Ultralytics).
        base_model: Pesos pré-treinados de partida.
        epochs: Número máximo de épocas.
        imgsz: Tamanho de entrada das imagens.
        batch: Tamanho do batch.
        project: Pasta de saída dos runs.
        name: Nome do experimento.
    """
    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=15,
        save=True,
        device="0" if _cuda_available() else "cpu",
        workers=4,
        exist_ok=True,
    )
    print(f"Treino concluído. Melhor peso salvo em: {results.save_dir}/weights/best.pt")

    # copia best.pt para video/weights/best.pt
    best = Path(results.save_dir) / "weights" / "best.pt"
    dest = Path(__file__).parent / "weights" / "best.pt"
    dest.parent.mkdir(exist_ok=True)
    import shutil
    shutil.copy(best, dest)
    print(f"Copiado para {dest}")


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning YOLOv8 para sangramento anômalo")
    parser.add_argument("--data", required=True, help="Caminho para dataset.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    train(args.data, args.model, args.epochs, args.imgsz, args.batch)
