# 🎫 Triagem inteligente de chamados de suporte com IA

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
© 2026 Matheus Brasil. Todos os direitos reservados.

Classificação automática de chamados de suporte: a partir do texto que o
usuário escreve ao abrir o chamado, a IA identifica a **categoria** em uma
das 7 áreas reais do dataset, define a **prioridade** por regras de
impacto, sugere a **primeira resposta** e indica a **meta de SLA**.

> **Teste agora, sem instalar nada:** [demonstração ao vivo](https://math4ez.github.io/Portfolio-PRINCIPAL/triagem-ia/) — escreva um chamado e veja a classificação na hora.

O projeto nasceu da rotina real de um analista de suporte N2: todo dia
chegam dezenas de chamados e a triagem manual consome o tempo que deveria ir
para a resolução.

## Demonstração

Chamado analisado na demo ao vivo (Outlook que não sincroniza):

![Demo — chamado classificado como Microsoft 365 (O365)](https://math4ez.github.io/Portfolio-PRINCIPAL/assets/triagem-ia.svg)

## Dados reais (não mais sintéticos)

O modelo é treinado e avaliado no dataset público
[**Classification of IT Support Tickets**](https://zenodo.org/records/7648117)
(Zenodo, **CC BY 4.0**, DOI 10.5281/zenodo.7648117): **2.229 chamados reais
anonimizados** de suporte de TI, na divisão oficial de **1.572 de treino e
657 de teste**, rotulados em 7 categorias. Os textos já vêm anonimizados
pela fonte (marcadores como `[NAME]`, `[COMPANY]` e `[LOCATION]`) e são
majoritariamente em inglês. Não há rótulo de prioridade no dataset.

`dados/preparar_dados.py` baixa **apenas os quatro CSVs oficiais**
(`X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`), confere o MD5
de cada um, junta textos e rótulos pelo id e grava
`dados/chamados_reais.csv` localmente (ignorado pelo Git). Nenhum chamado
real é versionado neste repo.

## O que ele faz

Dado um chamado como:

> "Outlook is not synchronizing and Teams keeps asking for credentials."

A saída é:

- **Categoria:** Microsoft 365 (O365)
- **Prioridade:** Média (regra de impacto — sem sinal de urgência nem de tarefa planejada)
- **SLA:** 1ª resposta em 4h · resolução em 8h
- **Sugestão:** verificar licença e status da conta no Microsoft 365,
  sincronização do Outlook/Teams e autenticação multifator.

## Como funciona

Um classificador de categoria com **TF-IDF + Regressão Logística
balanceada** (scikit-learn): TF-IDF de palavras (1–2 gramas) combinado ao
de caracteres (3–5 gramas) em um `FeatureUnion`. O balanceamento compensa
o desbalanceamento das classes no treino (de 45 a 546 exemplos).

A **prioridade não é prevista por ML**: o dataset não tem esse rótulo, e
inventar uma métrica seria desonesto. Ela é definida só por regras
explícitas e auditáveis de impacto, em português e inglês (ex.: "ninguém
consegue trabalhar", "audiência hoje", "urgent", "locked" → Alta;
"please install", "quando puder" → Baixa; sem sinal → Média).

### Métricas reais (conjunto de teste oficial, 657 chamados)

| Métrica | Valor |
| --- | --- |
| Acurácia (categoria) | **0,8052** |
| Precisão macro | 0,7915 |
| Recall macro | 0,7834 |
| F1 macro | **0,7827** |
| F1 ponderado | 0,8096 |

| Categoria (rótulo original) | Precisão | Recall | F1 | Suporte no teste |
| --- | ---: | ---: | ---: | ---: |
| Active Directory | 0,6087 | 0,5714 | 0,5895 | 49 |
| Computer-Services | 0,8857 | 0,7561 | 0,8158 | 41 |
| EOL | 1,0000 | 1,0000 | 1,0000 | 58 |
| Fileservice | 0,9917 | 0,8696 | 0,9266 | 138 |
| O365 | 0,6154 | 0,8696 | 0,7207 | 92 |
| Software | 0,5806 | 0,6207 | 0,6000 | 58 |
| Support general | 0,8585 | 0,7964 | 0,8263 | 221 |

Registro completo, com matriz de confusão, em `dados/metricas.json`
(gerado por `python triagem.py --avaliar`).

Leitura honesta: EOL e Fileservice têm vocabulário muito próprio e vão
bem; Active Directory, O365 e Software se confundem com "Support general"
e entre si, porque os textos reais são curtos, ruidosos e muitas vezes
genéricos. Há também muitos textos duplicados na base (610 no treino) e
125 textos de teste idênticos a textos de treino, o que pode inflar um
pouco a métrica. É o desempenho real neste dataset — não uma promessa
para outra organização.

A sugestão de primeira resposta e a meta de SLA derivam da categoria e da
prioridade, seguindo práticas de gestão de serviços de TI (ITIL). As metas
de SLA são valores de exemplo.

## Integração com o relatório de chamados

Este projeto se integra de forma leve ao
[Relatório automático de chamados de suporte](https://github.com/math4ez/relatorio-automatico-chamados-suporte):
os dois continuam independentes, mas compartilham um contrato CSV.

Depois de classificar um chamado, a demo e a interface Streamlit permitem
baixar `chamado-triado.csv`. Na demo do portfólio, o botão **Enviar para o
relatório** também transfere o registro no próprio navegador, sem servidor.
O arquivo contém:

```csv
id;abertura;fechamento;categoria;prioridade;status;sla_horas;confianca_categoria;origem_triagem;descricao
;2026-12-09 22:40:00;;Microsoft 365 (O365);Média;Aberto;8;0.56;triagem-ia;Outlook is not synchronizing
```

Assim, o fluxo fica completo: **texto do chamado → classificação por IA →
registro padronizado → indicadores de volume, resolução e SLA**.

## Como rodar

```bash
git clone https://github.com/math4ez/triagem-ia-chamados-suporte.git
cd triagem-ia-chamados-suporte
pip install -r requirements.txt
python dados/preparar_dados.py   # baixa só os 4 CSVs oficiais do Zenodo
```

**Linha de comando:**

```bash
python triagem.py "I cannot log on, my password is not accepted and the account seems locked"
python triagem.py "Outlook is not synchronizing" --csv > chamado-triado.csv
python triagem.py --avaliar   # métricas reais nos 657 chamados de teste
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
├── triagem.py                     # treino, classificação, avaliação e CLI
├── app.py                         # interface web com Streamlit
├── dados/
│   ├── preparar_dados.py          # baixa/prepara os 4 CSVs oficiais (Zenodo)
│   ├── metricas.json              # métricas registradas da avaliação
│   ├── brutos/                    # CSVs baixados (ignorado pelo Git)
│   └── chamados_reais.csv         # base preparada (ignorado pelo Git)
├── docs/
│   └── index.html                 # demonstração estática (HTML + JS)
├── tests/test_triagem.py          # contrato CSV e regras de prioridade
├── requirements.txt
├── LICENSE                        # MIT
└── README.md
```

## Decisões de arquitetura

### 1. Como foi moldado o banco de dados?

Não há banco de dados relacional. A base é o dataset público
*Classification of IT Support Tickets* (Zenodo, CC BY 4.0, DOI
10.5281/zenodo.7648117): 2.229 chamados reais anonimizados, divididos
oficialmente em 1.572 de treino e 657 de teste, com texto e uma de 7
categorias (Active Directory, Computer-Services, EOL, Fileservice, O365,
Software e Support general). `dados/preparar_dados.py` baixa só os quatro
CSVs oficiais, confere MD5, junta pelo id, anonimiza URLs/e-mails/números
longos residuais e grava `dados/chamados_reais.csv` com `id`, `texto`,
`categoria_original`, `categoria` (nome em português), `conjunto` e
`fonte` — arquivo local, ignorado pelo Git. O modelo fica em memória e as
classificações não são persistidas; para integração, um chamado
classificado pode ser exportado como uma linha CSV padronizada.

### 2. Como foi resolvida a parte de autenticação?

Não há autenticação, porque o projeto é uma CLI, uma interface Streamlit
local e uma demo estática, sem contas de usuário e sem persistência dos
chamados. Isso é adequado apenas para demonstração. Em um ambiente
corporativo, a triagem deveria ficar atrás de SSO/OAuth2, com permissões
por perfil, auditoria das classificações e proteção dos dados dos
chamados.

### 3. Como foram integrados os serviços externos, se houver?

A única integração externa é o download dos quatro CSVs oficiais do
Zenodo no script de preparação, com conferência de MD5. Não há chamada a
API de IA. A integração com os outros projetos do fluxo de suporte é
local: a demo recebe o texto sugerido pelo Assistente de suporte com RAG
por `sessionStorage` e envia o chamado classificado ao Relatório
automático de chamados pelo mesmo mecanismo ou por download/upload do CSV
padronizado. Na versão Python, a CLI e o Streamlit geram esse CSV. Assim,
os projetos continuam independentes e nenhum dado precisa sair do
navegador ou da máquina do usuário.

### 4. Como foram tratados os erros?

A interface impede classificar texto vazio e a CLI encerra com instruções
de uso quando o chamado não é informado. Se a base preparada não existe, a
CLI orienta rodar `dados/preparar_dados.py`; se o MD5 de um CSV não
confere, o arquivo é descartado e a preparação aborta; ids divergentes
entre textos e rótulos também abortam a preparação. Se o navegador
bloquear o `sessionStorage`, o CSV baixado continua disponível como
alternativa. A confiança da categoria é exibida, mas ainda não há limiar
que envie automaticamente casos incertos para revisão humana.

### 5. Como foi estruturado o projeto e por quê?

`triagem.py` concentra carregamento, treino, classificação, regras de
prioridade, avaliação, CLI e exportação do contrato CSV.
`dados/preparar_dados.py` isola a obtenção e a preparação do dataset
público, para o repo não redistribuir chamados reais. `app.py` contém
somente a interface Streamlit, `docs/index.html` é a demo estática e
`tests/test_triagem.py` protege o formato de integração com o relatório e
as regras de prioridade. Essa organização separa dados, lógica de IA e
apresentação, e permite reutilizar o mesmo núcleo em terminal, interface
web e integração por arquivo. A demo usa regras e palavras-chave para
reproduzir o comportamento; a confiança nela é uma estimativa da
demonstração, não a saída do modelo Python.

### 6. Como foi utilizada a IA dentro desse software?

Um classificador supervisionado de categoria: TF-IDF de palavras (1–2
gramas) e de caracteres (3–5 gramas), combinados em um `FeatureUnion`,
seguidos de regressão logística balanceada, treinado nos 1.572 chamados
reais de treino e avaliado nos 657 de teste (acurácia 0,8052, F1 macro
0,7827). A categoria define a sugestão de primeira resposta. A prioridade
**não** usa IA: o dataset não tem esse rótulo, então ela é definida só por
regras explícitas de impacto — como setor parado, audiência no mesmo dia,
"urgent" ou conta bloqueada — sem métrica associada. Não há LLM nem
serviço externo de IA.

## Limitações (honestidade técnica)

- Os chamados são reais, mas de **outra organização e majoritariamente em
  inglês**; o desempenho em português ou em outro service desk não foi
  medido e tende a ser menor sem re-treino local.
- Há muitos textos duplicados (610 no treino) e 125 textos de teste
  idênticos a textos de treino, o que pode inflar um pouco a métrica.
- Categorias genéricas ("Support general") e próximas (Active Directory,
  O365, Software) se confundem: F1 entre 0,59 e 0,72 nelas.
- A prioridade é regra de impacto, **sem métrica** — o dataset não traz
  esse rótulo. As metas de SLA são valores de exemplo e devem ser
  ajustadas à política de cada organização.
- O modelo é clássico (TF-IDF + regressão logística), não um LLM: é
  rápido, roda localmente e não precisa de chave de API — ideal para
  triagem.

## Próximos passos

- [ ] Conectar ao Azure AI Language para classificação e extração de entidades
- [x] Exportar CSV padronizado para o relatório automático de chamados
- [ ] Expor como API (FastAPI) para integrar ao sistema de chamados
- [x] Re-treinar com chamados reais anonimizados e medir no teste oficial
- [ ] Re-treinar com chamados reais da própria organização e medir em produção
- [ ] Adicionar detecção de sentimento/frustração do usuário

## Tecnologias

Python · scikit-learn · pandas · Streamlit · ITIL

## Fonte dos dados

*Classification of IT Support Tickets*, Zenodo, CC BY 4.0,
DOI [10.5281/zenodo.7648117](https://doi.org/10.5281/zenodo.7648117).

## Autor

**Matheus Brasil** — Analista de Suporte N2 · Governança de TI · Foco em IA

- LinkedIn: [linkedin.com/in/matheus-brasil-8a0528203](https://www.linkedin.com/in/matheus-brasil-8a0528203)
- GitHub: [github.com/math4ez](https://github.com/math4ez)
- Portfólio: [math4ez.github.io/Portfolio-PRINCIPAL](https://math4ez.github.io/Portfolio-PRINCIPAL/)

## Licença

© 2026 Matheus Brasil. Todos os direitos reservados. Este código é disponibilizado apenas para visualização no portfólio; não é permitido copiar, usar, modificar ou redistribuir sem autorização prévia.
