"""Dashboard Streamlit — visualização de scores, evidências e alertas."""
from __future__ import annotations

import json
from pathlib import Path

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Tech4 — Saúde da Mulher",
    page_icon="",
    layout="wide",
)

st.title("IA Multimodal para Saúde da Mulher")
st.caption("Análise clínica de vídeo, áudio e texto com detecção de anomalias em tempo real")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Configurações")
    session_id = st.text_input("Session ID (deixe vazio para gerar automaticamente)", value="")
    st.markdown("---")
    st.subheader("Pesos de fusão")
    w_video = st.slider("Vídeo", 0.0, 1.0, 0.45, 0.05)
    w_audio = st.slider("Áudio", 0.0, 1.0, 0.35, 0.05)
    w_text = st.slider("Texto", 0.0, 1.0, 0.20, 0.05)
    st.info("Nota: os pesos do lado cliente são apenas para visualização. O servidor usa pesos fixos.")

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_results, tab_alerts, tab_privacy = st.tabs(
    ["Upload & Análise", "Resultados", "Alertas", "Privacidade / LGPD"]
)

# ── Tab 1: Upload ─────────────────────────────────────────────────────────────
with tab_upload:
    st.subheader("Enviar arquivos para análise")

    col1, col2 = st.columns(2)
    with col1:
        video_file = st.file_uploader("Vídeo clínico (mp4, mov)", type=["mp4", "mov"])
        audio_file = st.file_uploader("Áudio da consulta (wav, mp3)", type=["wav", "mp3"])

    with col2:
        text_input = st.text_area(
            "Laudo / transcrição manual",
            height=150,
            placeholder="Cole aqui o texto do laudo ou notas clínicas...",
        )

    if st.button("Analisar", type="primary", use_container_width=True):
        if not video_file and not audio_file and not text_input.strip():
            st.warning("Envie ao menos uma modalidade (vídeo, áudio ou texto).")
        else:
            with st.spinner("Processando..."):
                files = {}
                data = {}
                if session_id:
                    data["session_id"] = session_id

                if video_file:
                    files["video"] = (video_file.name, video_file.read(), video_file.type)
                if audio_file:
                    files["audio"] = (audio_file.name, audio_file.read(), audio_file.type)
                if text_input.strip():
                    data["text"] = text_input.strip()

                try:
                    resp = requests.post(
                        f"{API_BASE}/analyze/full",
                        files=files if files else None,
                        data=data,
                        timeout=120,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state["last_result"] = result
                    st.success("Análise concluída!")
                    st.rerun()
                except requests.exceptions.ConnectionError:
                    st.error("API não acessível. Verifique se o servidor FastAPI está rodando em localhost:8000")
                except Exception as e:
                    st.error(f"Erro: {e}")

# ── Tab 2: Resultados ─────────────────────────────────────────────────────────
with tab_results:
    result = st.session_state.get("last_result")

    if not result:
        st.info("Nenhuma análise realizada ainda. Use a aba 'Upload & Análise'.")
    else:
        fused_score = result.get("fused_score", 0.0)
        risk_level = result.get("risk_level", "low")
        is_anomaly = result.get("is_anomaly", False)
        alert = result.get("alert_triggered", False)

        # Score principal
        col_score, col_risk, col_alert = st.columns(3)
        with col_score:
            st.metric("Score Consolidado", f"{fused_score:.2%}")
            st.progress(fused_score)
        with col_risk:
            colors = {"low": "green", "medium": "orange", "high": "red", "critical": "darkred"}
            st.metric("Nível de Risco", risk_level.upper())
        with col_alert:
            if alert:
                st.error("ALERTA DISPARADO")
            else:
                st.success("Sem alerta")

        st.markdown("---")
        st.subheader("Scores por modalidade")
        mod_scores = result.get("modality_scores", [])
        cols = st.columns(max(len(mod_scores), 1))
        for i, ms in enumerate(mod_scores):
            with cols[i]:
                st.metric(
                    ms["modality"].upper(),
                    f"{ms['score']:.2%}",
                    delta=None,
                )
                st.progress(ms["score"])

        st.markdown("---")
        st.subheader("Evidências detectadas")
        for ms in mod_scores:
            if ms.get("evidences"):
                with st.expander(f"{ms['modality'].upper()} — {len(ms['evidences'])} evidência(s)"):
                    for ev in ms["evidences"]:
                        conf_color = "red" if ev["confidence"] > 0.7 else "orange"
                        st.markdown(
                            f"**{ev['type']}** "
                            f"(confiança: :{conf_color}[{ev['confidence']:.0%}])"
                        )
                        st.caption(ev["description"])
                        if ev.get("timestamp_ms"):
                            st.caption(f"Timestamp: {ev['timestamp_ms']:.0f}ms")
                        if ev.get("frame"):
                            st.caption(f"Frame: {ev['frame']}")
                        st.divider()

        with st.expander("JSON completo"):
            st.json(result)

# ── Tab 3: Alertas ────────────────────────────────────────────────────────────
with tab_alerts:
    st.subheader("Histórico de alertas")
    alerts_path = Path("data/alerts.jsonl")
    if not alerts_path.exists():
        st.info("Nenhum alerta registrado ainda.")
    else:
        alerts = []
        with open(alerts_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    alerts.append(json.loads(line))

        if not alerts:
            st.info("Nenhum alerta registrado ainda.")
        else:
            st.metric("Total de alertas", len(alerts))
            for alert in reversed(alerts[-20:]):
                level = alert.get("risk_level", "low")
                col = {"low": "blue", "medium": "orange", "high": "red", "critical": "darkred"}.get(level, "grey")
                with st.container(border=True):
                    c1, c2, c3 = st.columns([2, 1, 1])
                    c1.write(f"**Session:** `{alert.get('session_id', 'N/A')}`")
                    c2.metric("Score", f"{alert.get('fused_score', 0):.2%}")
                    c3.write(f":{col}[{level.upper()}]")
                    st.caption(f"Timestamp: {alert.get('timestamp', '')}")
                    if alert.get("top_evidences"):
                        with st.expander("Evidências"):
                            for ev in alert["top_evidences"]:
                                st.write(f"- [{ev['modality']}] **{ev['type']}** ({ev['confidence']:.0%}): {ev['description']}")

# ── Tab 4: Privacidade / LGPD ─────────────────────────────────────────────────
with tab_privacy:
    st.subheader("Privacidade e Conformidade LGPD")

    st.markdown("""
    ### Medidas implementadas

    **1. Anonimização de dados**
    - Arquivos processados são identificados apenas por `session_id` (UUID aleatório).
    - Nomes de arquivo reais não são armazenados em logs de alertas.
    - Transcrições de áudio não são persistidas — apenas os scores e evidências.

    **2. Criptografia em repouso**
    - Uploads para o Azure Blob Storage utilizam criptografia AES-256 gerenciada pela Microsoft
      (habilitada por padrão em todas as contas de Storage).
    - Dados sensíveis nunca são gravados em texto plano em disco local.

    **3. Minimização de dados**
    - O sistema coleta apenas o mínimo necessário para a análise clínica.
    - Vídeos e áudios são excluídos do armazenamento local após upload ao Blob Storage.

    **4. Consentimento informado**
    - Em produção, o sistema deve exibir termo de consentimento antes do upload.
    - O processamento só deve ocorrer com ciência e autorização da paciente.

    **5. Direito de exclusão (Art. 18, LGPD)**
    - Os containers Azure podem ser configurados com política de retenção de 30 dias.
    - Para exclusão imediata: DELETE `/sessions/{session_id}` (a implementar em produção).

    **6. Acesso restrito**
    - Em produção, a API deve exigir autenticação (Bearer token / Azure AD).
    - Logs de alertas devem ser acessíveis apenas à equipe médica autorizada.

    **7. Base legal (Art. 11, LGPD — dados sensíveis de saúde)**
    - Tutela da saúde: processamento realizado por profissional de saúde no exercício de suas funções.
    - Consentimento explícito do titular dos dados antes do processamento.

    ---
    > **Aviso:** este sistema utiliza dados sintéticos/públicos para demonstração.
    > Em ambiente de produção, consulte um DPO (Data Protection Officer) e realize
    > um RIPD (Relatório de Impacto à Proteção de Dados Pessoais).
    """)
