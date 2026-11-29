# Anti-Money Laundering (AML) Detection — ML01 Project

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![UTC](https://img.shields.io/badge/UTC-GI05%20%7C%20ML01-blue)](https://www.utc.fr/)
[![CodeCarbon](https://img.shields.io/badge/Green%20AI-CodeCarbon-2ea44f.svg)](https://codecarbon.io/)

Project developed within the **ML01 — Initiation au Machine Learning** course at the **Université de Technologie de Compiègne (UTC)**.

---

## 👥 Authors & Team Members

- **Iago Rhudá Ramos**
- **Vivian Leite Fragoso**
- **Pinar Ozhan**
- **Michel Ahash Parthipan**

**Supervisors / Instructors:**
- Cyprien Gilet
- Khaled Belahcene

---

## 🎯 Project Overview & Objectives

Money laundering poses a substantial threat to the integrity of global financial systems. Traditional rule-based alerting systems face high rates of false positives and fail to detect increasingly sophisticated transactional behavior (e.g., smurfing, cycle networks, layered structuring).

This project focuses on **supervised binary classification** to detect fraudulent transactions (`Is Laundering` in {0, 1}) using machine learning algorithms covered throughout the ML01 course, complemented by advanced techniques and an explicit **Sustainable Engineering (Ingénierie Soutenable)** evaluation.

### Core Objectives:
1. **Exploratory Data Analysis (EDA):** In-depth analysis of volume, numerical and categorical features, missing values, class proportions, temporal patterns, and transaction amounts.
2. **Supervised Classification Modeling:** Implement, evaluate, and contrast models seen in class (Generative models, Logistic Regression, Perceptron, Decision Trees) and ensemble methods (Random Forest, Gradient Boosting).
3. **Rigorous Validation & Metrics:** Evaluate generalization error via identical cross-validation folds across all models and prioritize metrics suitable for imbalanced datasets (PR-AUC, ROC-AUC, Recall, Precision, F1-Score).
4. **Sustainable Engineering (Ingénierie Soutenable - IS):** Track computational carbon footprint and energy consumption using `CodeCarbon`, assessing the trade-off between predictive performance and model complexity (ADEME *Sobriété* vs. *Efficacité* scenarios).

---

## 📊 Dataset

We use the synthetic financial transaction dataset provided by IBM Research:
- **Source:** [IBM Transactions for Anti-Money Laundering (AML) — Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
- **Selected Subsets (All 6 Files Explored):** Due to database size considerations, the project leverages the complete **Small** transaction groups across both Low Imbalance (`LI`) and High Imbalance (`HI`):
  - **Low Imbalance (`LI`):**
    - `LI-Small_Trans.csv`: Financial transaction records with elevated laundering density.
    - `LI-Small_accounts.csv`: Account entities, corporate structures, and bank identifiers.
    - `LI-Small_Patterns.txt`: Multi-hop laundering network typologies (Cycles, Fan-In, Fan-Out, Stacks).
  - **High Imbalance (`HI`):**
    - `HI-Small_Trans.csv`: Transaction records under realistic banking surveillance conditions (<0.2% fraud).
    - `HI-Small_accounts.csv`: Corresponding account registry and legal entities.
    - `HI-Small_Patterns.txt`: Multi-hop laundering schemes under severe class rarity.

### Key Schemas & Features:

#### 1. Transactions (`*_Trans.csv`)
| Column | Description |
| :--- | :--- |
| `Timestamp` | Date and time of the transaction |
| `From Bank` | Originating financial institution identifier |
| `Account` (Sender) | Source account identifier |
| `To Bank` | Destination financial institution identifier |
| `Account.1` (Receiver) | Destination account identifier |
| `Amount Received` | Transaction amount received in destination currency |
| `Receiving Currency` | Currency code received (USD, EUR, etc.) |
| `Amount Paid` | Transaction amount paid in source currency |
| `Payment Currency` | Currency code paid |
| `Payment Format` | Transaction mechanism (Wire, ACH, Cheque, Credit Card, Cash) |
| **`Is Laundering`** | **Supervised Target** (`0` = Legitimate, `1` = Money Laundering) |

#### 2. Accounts Metadata (`*_accounts.csv`)
| Column | Description |
| :--- | :--- |
| `Bank Name` | Bank entity and jurisdiction (e.g. `China Bank #2820`, `France Bank #4585`) |
| `Bank ID` | Numeric bank code matching `From Bank` / `To Bank` |
| `Account Number` | Unique account identifier matching transaction senders/receivers |
| `Entity ID` | Unique legal entity code |
| `Entity Name` | Entity categorization (Corporation, Sole Proprietorship, Partnership, Individual) |

#### 3. Laundering Typologies (`*_Patterns.txt`)
Structured blocks capturing realistic synthetic money laundering typologies:
- **`FAN-OUT`:** One account dispersing funds across multiple smurf accounts.
- **`FAN-IN`:** Multiple smurf accounts aggregating funds into a central collector account.
- **`CYCLE`:** Closed loop transfers obscuring origin before returning capital.
- **`STACK`:** Layered sequential transfers across intermediate accounts.
- **`SCATTER-GATHER` / `GATHER-SCATTER`:** Mixed dispersion and funneling topologies.
- **`BIPARTITE` / `RANDOM`:** Multi-source to multi-destination obfuscation networks.

#### 4. Enriched Modelling Datasets (`*_Trans_Accounts.csv`)
Consolidated, production-ready tables generated by double-joining transactions with account entities and decomposing temporal features:
- **Decomposed Temporal Fields:** Replaces raw `Timestamp` strings with 6 native numerical features: `Year`, `Month`, `Day`, `Hour`, `Minute`, and `Day_Of_Week` (0 = Monday, ..., 6 = Sunday).
- **Node-Level Intelligence:** Enriches each transaction with `Sender_Entity_Type`, `Sender_Bank_Country`, `Receiver_Entity_Type`, and `Receiver_Bank_Country`.
- **Relational Interaction Features:** Includes flags for cross-bank transfers (`Is_Cross_Bank`), cross-border jurisdictional flows (`Is_Cross_Border`), and currency consistency (`Is_Same_Currency`).
- **Supervised Target:** `Is Laundering` (`0` = Legitimate, `1` = Money Laundering).

---

## 🔬 Methodology & Evaluation

In alignment with the **ML01 Evaluation Rubric (Grille Critériée)**:

```mermaid
flowchart LR
    A["Raw Data\n(LI-Small_Trans)"] --> B["EDA & Preprocessing\n(Missing values, distributions,\ntemporal & currency analysis)"]
    B --> C["Stratified Cross-Validation\n(Shared folds for all models)"]
    C --> D["Model Training\n- Naive Bayes / LDA\n- Logistic Regression\n- Decision Trees / Ensembles"]
    D --> E["Evaluation & Comparison\n(PR-AUC, ROC-AUC, Recall,\nF1-score, Confusion Matrix)"]
    D --> F["Green AI / Sustainable Impact\n(CodeCarbon: kWh & CO2 eq)"]
    E & F --> G["Deliverables\n- Poster (4x A3)\n- HTML Notebook"]
```

### 1. Data Preprocessing & EDA
- Missing value audit, dtype optimization (`category`, `int32`, `int8`).
- Distribution analysis of class imbalance (proportions π_k), amounts (log-scale), and temporal rhythms (hour of day, day of week).
- Banking networks and smurfing/fan-out transaction topology using `networkx`.

### 2. Model Zoo
- **Generative Classifiers:** Gaussian Naive Bayes, Linear Discriminant Analysis (LDA).
- **Discriminative & Linear Models:** Perceptron, Logistic Regression (L1/LASSO feature selection, L2 Ridge, ElasticNet).
- **Non-Linear & Ensembles:** Decision Trees (pruned for interpretability and low energy footprint), Random Forest, XGBoost / LightGBM.

### 3. Fair Generalization & Evaluation
- **Stratified K-Fold CV:** All algorithms are benchmarked on the exact same folds.
- **Evaluation Criteria:** Because AML is heavily imbalanced, standard accuracy is misleading. Primary evaluation relies on:
  - **Precision-Recall AUC (PR-AUC / Average Precision)**
  - **Recall / Sensitivity** (minimizing undetected laundering transactions)
  - **Precision** (controlling costly false alarms for compliance officers)
  - **F1-Score / Balanced Accuracy**
  - **ROC-AUC**

### 4. Ingénierie Soutenable (Green AI)
- Energy consumption (kWh) and CO2e emissions are logged during training and inference using [`CodeCarbon`](https://codecarbon.io/).
- Exploration of low-tech, frugal models (e.g., pruned decision trees or LASSO-sparse regressions) that maintain high predictive utility while drastically cutting compute requirements.
- Positioning relative to ADEME environmental scenarios: **Scénario 3 (Technologies Vertes)** and **Scénario 4 (Pari Réparateur)**, focusing on *Efficacité* (efficiency) and *Sobriété* (frugality).

---

## 📅 Key Deadlines & Deliverables

| Deliverable | Format | Deadline | Notes |
| :--- | :--- | :--- | :--- |
| **Poster** | PDF (4 independent A3 sections) | **06/12/2026 at 23:59** | Submitted on Moodle |
| **Project Notebook** | HTML export of Jupyter Notebook | **16/12/2026 at 23:59** | Code, outputs, interpretations |
| **Oral Presentation** | Poster session (Hall PG2, UTC) | **17/12/2026 (14:15 – 16:15)** | Q&A and peer interactions |

---

## 📂 Repository Structure

```text
AML-ML01/
├── README.md                 # Project documentation and specifications
├── requirements.txt          # Python dependencies
├── LICENSE                   # Open-source license (MIT)
├── aml_eda.py                # Reusable OOP library for data loading & exploratory analysis
├── ML01_Project_EDA.ipynb    # Interactive notebook for EDA, visualizations & insights
├── .gitignore                # Git ignore patterns
└── .local/                   # Course resources and project guidelines (ignored by git)
    └── instructions/
        └── ML01_Slides_présentation_projets.pdf
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- `git`

### 2. Clone the Repository
```bash
git clone https://github.com/iago-rhuda/AML-ML01.git
cd AML-ML01
```

### 3. Create & Activate a Virtual Environment
```bash
# On Linux / macOS:
python -m venv .venv
source .venv/bin/activate

# On Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download the Data
1. Visit the [Kaggle Dataset Page](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?select=LI-Small_Trans.csv).
2. Download `LI-Small_Trans.csv` (and optionally `HI-Small_Trans.csv`).
3. Place the CSV files in a `Dataset/` folder at the project root or in your Google Drive (if using Google Colab). The `AMLDataLoader` in `aml_eda.py` automatically detects local folders and standard Google Drive paths.

### 6. Run the EDA & Modeling Notebooks
- **Exploratory Data Analysis Notebook:**
  ```bash
  jupyter notebook ML01_Project_EDA.ipynb
  ```
- **Rigorous Modeling & SMOTE Pipeline (Hayat & Magnier 2025 compliant):**
  ```bash
  jupyter notebook ML01_Project_Modeling.ipynb
  ```
- **Python EDA Pipeline:**
  ```bash
  python aml_eda.py
  ```

---

## 📋 Evaluation Criteria (Summary)

The project is assessed out of **20 points** across 5 pillars:
- **A. Organization & Autonomy (3 pts):** Steady progress, proactive assistance seeking.
- **B. Concepts, Methods & Models (8 pts):** Relevant prior data analysis (B.1), diversity and justification of models (B.2), identical cross-validation (B.3), and multi-metric performance evaluation (B.4).
- **C. Sustainable Engineering (1 pt):** Real carbon/energy impact evaluation and model optimization.
- **D. Presentation & Notebook (6 pts):** Visual and instructional quality of the A3 poster (D.1), sound defense of methodology (D.2), and cleanly documented, reproducible notebook (D.3).
- **E. Individual Contribution (2 pts):** Active involvement of each team member.
