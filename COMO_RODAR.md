# Como rodar o projeto

## 1. Instalar dependências (Python 3.11–3.13)

```bash
cd c:\Users\Quezia\Projetos\tech4

# Core: API, dashboard, áudio, texto, anomalias (sem GPU)
pip install -r requirements.txt

# ML (opcional — só para treino/inferência real do YOLOv8):
pip install -r requirements-ml.txt
```

> **Python 3.13**: `torch<2.6` não tem wheel para 3.13.
> `requirements-ml.txt` usa `torch>=2.6.0` que é compatível.

## 2. Gerar dados sintéticos e validar o pipeline (sem Azure, sem GPU)

```bash
cd c:\Users\Quezia\Projetos\tech4
python data/generate_all.py
```

Gera os arquivos de exemplo e imprime os scores dos 4 casos de teste.

## 3. Rodar a API

```bash
cd c:\Users\Quezia\Projetos\tech4
uvicorn api.main:app --reload
```

Acesse: <http://localhost:8000/docs>

## 4. Rodar o dashboard

Em outro terminal:

```bash
cd c:\Users\Quezia\Projetos\tech4
streamlit run dashboard/app.py
```

Acesse: <http://localhost:8501>

## 5. Configurar Azure (opcional — necessário para transcrição real)

```bash
copy .env.example .env
# edite .env com as credenciais Azure
```

## 6. Rodar com Docker

```bash
cd c:\Users\Quezia\Projetos\tech4
docker-compose up --build
```

## 7. Treinar YOLOv8 (Dev A)

```bash
pip install -r requirements-ml.txt
python video/train.py --data video/dataset.yaml --epochs 50
```
