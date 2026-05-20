# Tech Challenge Fase 4 — IA Multimodal para Saúde da Mulher

Pipeline de análise multimodal (vídeo + áudio + texto) para detecção precoce de riscos em saúde materna e ginecológica.

## Funcionalidades

| Módulo | O que faz |
|--------|-----------|
| **Vídeo** | YOLOv8 fine-tuned para detecção de sangramento anômalo em procedimentos clínicos |
| **Áudio** | Azure Speech-to-Text + librosa (prosódia) + classificador de padrões clínicos |
| **Texto** | Azure AI Language + regras para laudos e transcrições |
| **Fusão** | Late fusion ponderada dos scores das três modalidades |
| **Anomalia** | Isolation Forest + regras de limiar + despacho de alerta |
| **Dashboard** | Streamlit com visualização de scores, evidências e histórico de alertas |

## Estrutura

```
/api          → FastAPI (orquestração + endpoints de upload)
/video        → YOLOv8 (treino + inferência)
/audio        → transcrição, prosódia e classificação
/text         → NLP de laudos
/fusion       → normalização de scores + late fusion
/anomaly      → detecção e regras de alerta
/dashboard    → Streamlit
/azure        → integração com serviços de nuvem
/docs         → contrato de dados + relatório técnico
/data         → datasets de exemplo (não versionar dados sensíveis)
```

## Pré-requisitos

- Python 3.11
- Conta Azure com Speech, AI Language e Blob Storage
- (Opcional) GPU com CUDA para treino/inferência do YOLOv8

## Configuração

```bash
cp .env.example .env
# Edite .env com suas credenciais Azure
pip install -r requirements.txt
```

## Executar localmente

```bash
# API
uvicorn api.main:app --reload

# Dashboard (em outro terminal)
streamlit run dashboard/app.py
```

## Executar com Docker

```bash
docker-compose up --build
```

- API: http://localhost:8000
- Dashboard: http://localhost:8501
- Docs da API: http://localhost:8000/docs

## Treinar YOLOv8

```bash
python video/train.py --data video/dataset.yaml --epochs 50
```

## Fluxo de análise

```
Arquivo → API /analyze/full
              ↓
    ┌─────────┼─────────┐
  Vídeo     Áudio     Texto
  YOLOv8  librosa+    NLP +
          Azure STT   regras
    └─────────┼─────────┘
              ↓
         Fusão (late)
              ↓
      Isolation Forest
       + regras limiar
              ↓
         Alerta (webhook + log)
              ↓
        Dashboard Streamlit
```

## Stack

- **Python 3.11** | **FastAPI** | **Streamlit**
- **YOLOv8** (Ultralytics) | **OpenCV** | **librosa**
- **Azure Speech-to-Text** | **Azure AI Language** | **Azure Blob Storage**
- **scikit-learn** (Isolation Forest)
- **Docker**
