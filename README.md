# 🎫 Triagem inteligente de chamados de suporte com IA

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![Licença MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-green)

Classificação automática de chamados de suporte N2: a partir do texto que o
usuário escreve ao abrir o chamado, a IA identifica a **categoria**, a
**prioridade**, sugere a **primeira resposta** e indica a **meta de SLA**.

> **Teste agora, sem instalar nada:** [demonstração ao vivo](https://math4ez.github.io/Portfolio-PRINCIPAL/triagem-ia/) — escreva um chamado e veja a classificação na hora.

O projeto nasceu da rotina real de um analista de suporte N2: todo dia
chegam dezenas de chamados e a triagem manual consome o tempo que deveria ir
para a resolução.

## Demonstração

Chamado analisado na demo ao vivo (rede fora do ar, setor parado):

![Demo — chamado de rede classificado como Rede / Alta](docs/screenshots/demo-rede.png)

Outro exemplo (impressora que não imprime):

![Demo — chamado de impressão classificado como Impressão / Média](docs/screenshots/demo-impressao.png)

Interface web em Streamlit (versão com o modelo treinado):

![Interface Streamlit da triagem](docs/screenshots/streamlit.png)

## O que ele faz

Dado um chamado como:

> "A internet do setor caiu e ninguém consegue acessar os sistemas."

A saída é:

- **Categoria:** Rede (confiança 0.47 no modelo treinado — ver nota abaixo)
- **Prioridade:** Alta
- **SLA:** 1ª resposta em 1h · resolução em 4h
- **Sugestão:** verificar link, switch e DHCP do setor; testar outro ponto
  de rede e confirmar se o problema atinge um usuário ou todo o setor.

## Como funciona

Dois classificadores treinados com **TF-IDF + Regressão Logística**
(scikit-learn) sobre uma base de 100 chamados de exemplo em português.
A prioridade é **híbrida**: o modelo de ML é ajustado por regras explícitas
de impacto (ex.: "todo o setor parado", "audiência hoje"), porque na triagem
real o impacto pesa tanto quanto o texto do chamado.

| Modelo | O que prevê | Classes | Acurácia (validação cruzada, 5 folds) |
| --- | --- | --- | --- |
| Categoria | Área do problema | Rede, Acesso, Software, Hardware, Impressão | **0,87** |
| Prioridade | Urgência do chamado | Alta, Média, Baixa | **0,61** |

A sugestão de primeira resposta e a meta de SLA derivam da categoria e da
prioridade, seguindo práticas de gestão de serviços de TI (ITIL).

### Por que a prioridade acerta menos (0,61)?

Honestidade técnica: a categoria depende quase só das palavras do chamado
("impressora", "senha", "internet"), então o modelo aprende bem. A
prioridade depende do **contexto que não está no texto** — quantas pessoas
estão paradas, se tem audiência hoje, se o sistema é crítico. O mesmo
chamado ("a impressora não imprime") pode ser Baixa num setor e Alta na
véspera de uma audiência. Por isso a prioridade é híbrida (modelo + regras
de impacto) e, com chamados reais, a acurácia tende a melhorar: o modelo
passa a aprender o contexto da organização. As confianças do modelo
treinado em textos novos ficam entre 0,47 e 0,57 — o classificador acerta a
categoria, mas sem muita margem, o que é esperado numa base sintética de
apenas 100 exemplos.

## Como rodar

```bash
git clone https://github.com/math4ez/triagem-ia-chamados-suporte.git
cd triagem-ia-chamados-suporte
pip install -r requirements.txt
```

**Linha de comando:**

```bash
python triagem.py "O computador do plenário não liga e a audiência é hoje"
python triagem.py --avaliar   # acurácia numa divisão treino/teste
```

**Interface web (Streamlit):**

```bash
streamlit run app.py
```

**Demonstração estática (sem servidor):**

Abra `docs/index.html` no navegador — é a mesma demonstração que está no ar
no portfólio. Ela replica as regras de palavras-chave por categoria e as
regras de impacto da prioridade; a confiança ali é uma estimativa, não a
saída do modelo treinado.

## Estrutura

```
├── triagem.py                     # treino, classificação e CLI
├── app.py                         # interface web com Streamlit
├── dados/chamados_exemplo.csv     # base sintética de 100 chamados (PT-BR)
├── docs/
│   ├── index.html                 # demonstração estática (HTML + JS)
│   └── screenshots/               # prints da demo e do Streamlit
├── requirements.txt
├── LICENSE                        # MIT
└── README.md
```

## Limitações (honestidade técnica)

- A base de treino é **sintética e pequena** (100 exemplos), criada para
  demonstração. Com chamados reais, a acurácia melhora bastante.
- O modelo é clássico (TF-IDF + regressão logística), não um LLM: é rápido,
  roda localmente e não precisa de chave de API — ideal para triagem.
- A prioridade (0,61) é o ponto fraco conhecido — ver a explicação acima.
- As metas de SLA são valores de exemplo e devem ser ajustadas à política
  de cada organização.

## Próximos passos

- [ ] Conectar ao Azure AI Language para classificação e extração de entidades
- [ ] Expor como API (FastAPI) para integrar ao sistema de chamados
- [ ] Re-treinar com chamados reais (anonimizados) e medir a acurácia em produção
- [ ] Adicionar detecção de sentimento/frustração do usuário

## Tecnologias

Python · scikit-learn · pandas · Streamlit · ITIL

## Autor

**Matheus Brasil** — Analista de Suporte N2 · Governança de TI · Foco em IA

- LinkedIn: [linkedin.com/in/matheus-brasil-8a0528203](https://www.linkedin.com/in/matheus-brasil-8a0528203)
- GitHub: [github.com/math4ez](https://github.com/math4ez)
- Portfólio: [math4ez.github.io/Portfolio-PRINCIPAL](https://math4ez.github.io/Portfolio-PRINCIPAL/)
