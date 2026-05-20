"""Gera arquivos de texto clínico sintético para testar o pipeline de NLP.

Execução:
    python data/generate_synthetic_text.py

Saída:
    data/samples/text/laudo_normal.txt
    data/samples/text/laudo_hemorragia.txt        → risco materno alto
    data/samples/text/laudo_violencia.txt         → violência doméstica
    data/samples/text/laudo_depressao_pp.txt      → depressão pós-parto
    data/samples/text/laudo_ginecologico.txt      → risco ginecológico
    data/samples/text/transcricao_ansiedade.txt   → padrão de ansiedade
"""
from __future__ import annotations

from pathlib import Path

OUT_DIR = Path(__file__).parent / "samples" / "text"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES: dict[str, str] = {
    "laudo_normal.txt": """
LAUDO DE CONSULTA GINECOLÓGICA
Data: 2026-05-20
Paciente: [Anonimizado]

Queixa principal: consulta de rotina pré-natal.
Exame físico: pressão arterial 120/80 mmHg. Batimentos cardíacos fetais regulares.
Útero compatível com idade gestacional. Sem edemas.

Conclusão: gestação de baixo risco, evoluindo adequadamente.
Retorno em 4 semanas.
""".strip(),

    "laudo_hemorragia.txt": """
LAUDO DE ATENDIMENTO OBSTÉTRICO — URGÊNCIA
Data: 2026-05-20
Paciente: [Anonimizado]

Paciente chega à UPA com sangramento excessivo e dor abdominal intensa.
Suspeita de descolamento prematuro de placenta. Pressão arterial 90/60 mmHg.
Histórico de pré-eclâmpsia na gestação anterior.

Conduta: internação imediata. Solicitados exames de coagulação.
Equipe obstétrica acionada. Risco de hemorragia e ruptura uterina avaliados.

ALERTA: paciente em estado crítico. Monitoramento contínuo iniciado.
""".strip(),

    "laudo_violencia.txt": """
RELATÓRIO DE ATENDIMENTO — MEDICINA SOCIAL
Data: 2026-05-20
Paciente: [Anonimizado]

Paciente comparece com hematoma suspeito na região dorsal e fratura suspeita
no punho direito. Relata ter caído, porém apresenta inconsistência no relato.

Durante entrevista privada com assistente social, paciente menciona que o
companheiro frequentemente bate e ameaça. Relata medo dele e diz que
não posso sair de casa sem autorização.

Conduta: acionado protocolo de violência doméstica. Notificação compulsória
realizada. Encaminhamento para abrigo e orientação jurídica.

Presença de lesão por agressão confirmada pelo exame físico.
""".strip(),

    "laudo_depressao_pp.txt": """
AVALIAÇÃO PSIQUIÁTRICA — PUERPÉRIO
Data: 2026-05-20
Paciente: [Anonimizado] — 6 semanas pós-parto

Paciente relata sentir-se muito triste desde o parto. Refere sem energia,
sem vontade de cuidar do bebê e chora com frequência sem motivo aparente.
Apresenta pensamentos de desesperança e sensação de que não consegue
ser boa mãe.

Triagem Edinburgh Postnatal Depression Scale: 18 pontos (ponto de corte: 13).

Hipótese diagnóstica: depressão pós-parto de intensidade moderada a grave.
Iniciado acompanhamento com psicoterapia e avaliação para farmacoterapia.
Psicose puerperal descartada no momento.
""".strip(),

    "laudo_ginecologico.txt": """
LAUDO ANATOMOPATOLÓGICO
Data: 2026-05-20
Espécime: biópsia de colo uterino

Macroscopia: fragmento de 1,2 cm × 0,8 cm, irregular.
Microscopia: proliferação epitelial atípica com características de
carcinoma de células escamosas invasor.

Conclusão: carcinoma (neoplasia maligna) de colo uterino confirmado.
Estadiamento e conduta oncológica a serem definidos pelo serviço de ginecologia.
Encaminhamento urgente para oncologia.
""".strip(),

    "transcricao_ansiedade.txt": """
[Transcrição de consulta — gerada por Azure Speech-to-Text]

Médica: Como você está se sentindo?
Paciente: Doutora, eu tô muito nervosa... sinto muita ansiedade toda hora.
Tô preocupada com tudo, com o bebê, com o marido, com o trabalho...
Às vezes dá um pânico que eu não consigo respirar, sabe?
Fico agitada sem conseguir parar.

Médica: Há quanto tempo está assim?
Paciente: Faz umas três semanas. Tenho medo que seja alguma coisa grave.
Não tô conseguindo dormir direito por causa da preocupada que fico.
""".strip(),
}


if __name__ == "__main__":
    for filename, content in SAMPLES.items():
        path = OUT_DIR / filename
        path.write_text(content, encoding="utf-8")
        print(f"Gerado: {filename}")

    print(f"\nArquivos salvos em: {OUT_DIR.resolve()}")
