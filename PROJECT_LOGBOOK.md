# 📓 Diário de Bordo — Projeto AML-ML01 (UTC)

> **UV:** ML01 — Initiation au Machine Learning  
> **Instituição:** Université de Technologie de Compiègne (UTC)  
> **Semestre:** Automne 2026 (A26)  
> **Enseignants:** Cyprien Gilet, Khaled Belahcene  
> **Equipe de Projeto:**
> - Iago Rhudá Ramos
> - Vivian Leite Fragoso
> - Pinar Ozhan
> - Michel Ahash Parthipan  
> **Repositório:** [https://github.com/iago-rhuda/AML-ML01](https://github.com/iago-rhuda/AML-ML01)  
> **Dataset Base:** [IBM Transactions for Anti-Money Laundering (AML) — Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

---

## 🎯 Objetivo Geral do Diário de Bordo
Registrar de forma cronológica, transparente e reprodutível todas as discussões, decisões técnicas, experimentos, criações de código, pré-processamentos e resultados obtidos ao longo do desenvolvimento do projeto de Machine Learning.

---

## 📅 Linha do Tempo e Registros de Sessões

### 🗓️ Sessão 1 — 18 de Novembro de 2026 (Manhã)
**Foco:** Planejamento arquitetural, diretrizes da disciplina, exploração dos dados e consolidação do dataset enriquecido.

#### 1. Análise das Diretrizes & Rubrica de Avaliação (ML01)
- **Leitura do Guia Oficial:** Analisamos os slides de apresentação do projeto (`.local/instructions/ML01_Slides_présentation_projets.pdf`).
- **Mapeamento da Grille Critériée (20 pontos):**
  - **A. Organização do Grupo (3 pts):** Gestão de prazos e autonomia proativa.
  - **B. Mobilização de Conceitos, Métodos e Modelos (8 pts):**
    - B.1: Análises exploratórias prévias pertinentes e bem ilustradas.
    - B.2: Aplicação obrigatória dos modelos vistos em aula (Naive Bayes, Regressão Logística, Perceptron, Árvores) e justificativa teórica.
    - B.3: Avaliação justa da generalização com a **mesma validação cruzada** para todos os modelos.
    - B.4: Métricas múltiplas pertinentes e interpretadas além da acurácia global.
  - **C. Ingénierie Soutenable - IS (1 pt):** Medição de pegada de carbono/energia (`CodeCarbon`), reflexão sobre modelos frugais (*Low-tech*) vs. complexos, posicionamento nos cenários ADEME (*Efficacité* e *Sobriété*).
  - **D. Apresentação via Pôster e Notebook (6 pts):** Pôster em 4 seções A3 independentes (entrega 06/12/2026) e Notebook HTML reproduzível (entrega 16/12/2026).
  - **E. Avaliações Individuais (2 pts).**

#### 2. Elaboração da Documentação Oficial do Repositório
- Criação e estruturação do [README.md](file:///c:/Users/iagor/Documents/UTC/GI05/ML01/Projet/AML-ML01/README.md) contendo identificação completa dos membros, professores, badges, escopo do problema, tabelas de schemas dos dados, workflow em Mermaid, critérios de avaliação e guia de instalação.

#### 3. Auditoria e Exploração dos 6 Arquivos de Dados
- Identificação da estrutura real do banco de dados no Google Drive montado (`G:\Meu Drive\UTC\GI05\ML01\Project\Dataset`), contendo os 6 arquivos:
  - `LI-Small_Trans.csv` (650 MB, ~6.9M transações com densidade elevada de fraude).
  - `LI-Small_accounts.csv` (47 MB, 712.688 contas com nomes de bancos, IDs e tipos de entidades).
  - `LI-Small_Patterns.txt` (99 KB, 117 blocos de topologias de lavagem simuladas pelo AMLSim).
  - `HI-Small_Trans.csv` (475 MB, ~5.0M transações com desbalanceamento severo <0.2%).
  - `HI-Small_accounts.csv` (34 MB, 518.581 contas registradas).
  - `HI-Small_Patterns.txt` (323 KB, 370 blocos de esquemas de lavagem).
- **Refatoração da Biblioteca `aml_eda.py`:**
  - Criação de parser com expressões regulares (`parse_patterns_file`) para converter blocos textuais (`BEGIN/END LAUNDERING ATTEMPT`) em DataFrames com contagem de *hops*.
  - Criação de novos métodos visuais: `plot_accounts_distribution()`, `plot_accounts_per_bank()`, `cross_analyze_accounts_and_transactions()`, `plot_patterns_typologies()`, `plot_pattern_hop_lengths()` e ampliação do `compare_aml_datasets()`.
- **Atualização do Notebook `ML01_Project_EDA.ipynb`:**
  - Notebook expandido para **34 células**, cobrindo com paridade total as análises de transações, contas e padrões para ambos os conjuntos (`LI` e `HI`).

#### 4. Estratégia Formal para Desbalanceamento Extremo
- Atualização e consolidação do arquivo estratégico [extreme_class_imbalance.md](file:///c:/Users/iagor/Documents/UTC/GI05/ML01/Projet/AML-ML01/extreme_class_imbalance.md) em inglês:
  - **Validação Temporal (*Time-Series Split*):** Prevenção estrita de vazamento do futuro (*lookahead bias*).
  - **Métricas:** Descarte da acurácia global e adoção de PR-AUC, Recall, $F_2$-Score e Recall@Precision.
  - **Equilíbrio de Classes:** Ponderação de classes (*Class Weights*), *Under-Sampling* inteligente no treino e **incorporação formal do SMOTE / Borderline-SMOTE / SMOTE-NC** para comparar ganhos preditivos versus tempo de CPU/energia.
  - **Arquitetura em Cascata (*Two-Step Learning*):** Filtro *low-tech* leve descartando ~98% das transações legítimas + classificador especialista para os 2% suspeitos, demonstrando os princípios de sobriedade energética da ADEME.

#### 5. Execução do Duplo Join, Decomposição do Timestamp e Geração das Tabelas Enriquecidas
- **Decisão Técnica:** 
  - Unir transações e contas através de um *Double Join* (uma junção para o remetente `Account` e outra para o destinatário `Account.1`).
  - **Eliminação do campo único `Timestamp`:** A coluna de texto bruta `Timestamp` (`%Y/%m/%d %H:%M`) foi decomposta em 6 campos numéricos nativos e atômicos:
    - `Year` (int16)
    - `Month` (int8)
    - `Day` (int8)
    - `Hour` (int8)
    - `Minute` (int8)
    - `Day_Of_Week` (int8: 0 = Segunda-feira, ..., 6 = Domingo)
  - Esta transformação elimina a necessidade de parsing de strings em tempo de treino, reduz o consumo de memória e fornece features cíclicas diretamente utilizáveis pelos algoritmos de ML.
- **Execução:** Processamento em *streaming* por lotes de 500.000 linhas via script otimizado.
- **Resultados gerados e salvos diretamente no Google Drive:**
  - `G:\Meu Drive\UTC\GI05\ML01\Project\Dataset\LI\LI-Small_Trans_Accounts.csv` (6.924.049 linhas, 23 colunas, 100% de match).
  - `G:\Meu Drive\UTC\GI05\ML01\Project\Dataset\HI\HI-Small_Trans_Accounts.csv` (5.078.345 linhas, 23 colunas, 100% de match).
- **Estrutura final das 23 colunas ordenadas:**
  1. `Year`, `Month`, `Day`, `Hour`, `Minute`, `Day_Of_Week` (temporais)
  2. `From Bank`, `Account`, `To Bank`, `Account.1` (identificadores)
  3. `Amount Received`, `Receiving Currency`, `Amount Paid`, `Payment Currency`, `Payment Format` (financeiros)
  4. `Sender_Entity_Type`, `Sender_Bank_Country`, `Receiver_Entity_Type`, `Receiver_Bank_Country` (perfil das contas)
  5. `Is_Cross_Bank`, `Is_Cross_Border`, `Is_Same_Currency` (interações e discrepâncias)
  6. `Is Laundering` (alvo supervisionado)

---

## 🧭 Próximos Passos (Roadmap de Execução)

- [ ] **Passo 1:** Configurar a rotina de validação temporal (*Purged Walk-Forward Time-Series Split*) utilizando as novas tabelas enriquecidas.
- [ ] **Passo 2:** Implementar a codificação de variáveis categóricas (Target Encoding / One-Hot) e normalização robusta para as quantias.
- [ ] **Passo 3:** Treinar e registrar o baseline dos modelos nucleares da disciplina (Gaussian Naive Bayes, LDA, Regressão Logística L1/L2, Perceptron e Árvore de Decisão).
- [ ] **Passo 4:** Avaliar o impacto das estratégias de resampling (Baseline sem peso vs. Class Weights vs. Under-Sampling vs. SMOTE-NC).
- [ ] **Passo 5:** Instrumentar as medições de consumo elétrico e pegada de carbono com a biblioteca `CodeCarbon`.
- [ ] **Passo 6:** Treinar os modelos de teto/benchmark (*Balanced Random Forest* e *LightGBM*) e validar a arquitetura em cascata (*Two-Step Learning*).
- [ ] **Passo 7:** Produção dos entregáveis: confecção das 4 seções A3 do Pôster (prazo 06/12/2026) e formatação final do Notebook HTML (prazo 16/12/2026).

