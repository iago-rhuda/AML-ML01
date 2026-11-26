# Strategy & Implementation Plan for Extreme Class Imbalance (AML - ML01)

This document establishes the strategic implementation plan to address **extreme class imbalance** in the Anti-Money Laundering (AML) detection project. It outlines **what will be used and why**, as well as **what will NOT be used (or used with strict limitations) and why**, aligning:
1. Operational and regulatory constraints of real-world banking compliance.
2. The syllabus and **Evaluation Rubric (Grille Critériée)** of the **ML01 (UTC)** course taught by Cyprien Gilet and Khaled Belahcene.
3. Sustainable Engineering standards (**Ingénierie Soutenable - Green AI / ADEME**) tracked via `CodeCarbon`.

---

## 1. What WILL Be Used and WHY (Adopted Methodology)

### 1.1 Non-Aleatory Temporal Sampling (*Time-Series Split / Purged Walk-Forward CV*)
- **What it is:** Chronological data partitioning based on transaction `Timestamp` (training strictly on past data and testing on future data), replacing standard random k-fold splits.
- **Why use it:**
  - **Banking Reality:** Financial institutions operate in real time and never have access to future transaction data. Random sampling causes *lookahead bias* (temporal data leakage), allowing models to learn from future events to predict the past.
  - **ML01 Rubric Compliance (Criterion B.3):** The rubric awards maximum score when *"The exact same cross-validation is performed across each classifier for a fair comparison"*. We apply the **identical temporal folds** across all baseline, resampled, and candidate models.

---

### 1.2 Specialized Evaluation Metrics: Recall, PR-AUC, and $F_2$-Score
- **What it is:** Discarding standard overall accuracy in favor of asymmetric metrics centered on the minority laundering class (`Is Laundering = 1`).
- **Why use it:**
  - **The Accuracy Fallacy:** In `HI-Small`, where laundering accounts for only ~0.15% of transactions, a naive classifier that blindly predicts all transactions as legitimate achieves **99.85% accuracy**, while catching **zero financial crimes**.
  - **Asymmetric Cost Matrix in Financial Compliance:**
    - **False Negative (FN):** Letting an illicit laundering operation pass undetected leads to catastrophic regulatory penalties (FATF/GAFI, FinCEN, ACPR fines reaching billions of dollars), bank charter revocation, and severe reputational damage. Recall (Sensitivity) measures the proportion of intercepted crimes and is the primary objective.
    - **False Positive (FP):** Flagging a legitimate customer transaction incurs operational investigation overhead (compliance officer manual review time and *alert fatigue*).
  - **Selected Metric Suite:**
    1. **PR-AUC (Precision-Recall Area Under Curve / Average Precision):** The gold standard for extreme rarity. ROC-AUC produces misleadingly optimistic scores because the massive true negative volume ($TN$) dilutes surges in false alarms in the False Positive Rate denominator ($FP / [FP + TN]$).
    2. **Recall / Sensitivity:** Direct measure of intercepted laundering operations.
    3. **$F_2$-Score ($\beta = 2$):** Weighted metric that penalizes False Negatives twice as heavily as False Positives, mathematically mirroring the compliance loss function.
    4. **Recall at Fixed Minimum Precision (e.g., Recall@Precision $\ge 15\%$):** Industry benchmark ensuring alert queues remain operationally tractable for compliance teams.
  - **Rubric Alignment (Criterion B.4):** Fulfills the requirement of calculating multiple justified evaluation criteria with thorough interpretation.

---

### 1.3 Synthetic Over-Sampling (*SMOTE, Borderline-SMOTE, and SMOTE-NC*)
- **What it is:** Synthesizing artificial instances of the minority money laundering class (`Is Laundering = 1`) along the feature vectors connecting k-nearest minority neighbors.
- **Why use it:**
  - **Overcoming Extreme Rarity:** In severe imbalance settings (such as `HI-Small`), classifiers tend to treat positive cases as isolated outliers. SMOTE expands and enriches the minority decision region, preventing decision boundaries from collapsing.
  - **Comparative Variant Study:**
    1. **Standard SMOTE:** Generates synthetic samples uniformly between positive instances to establish the baseline over-sampling effect.
    2. **Borderline-SMOTE:** Concentrates generation specifically on borderline minority instances that are near the decision boundary with legitimate transactions, where misclassification risk is highest.
    3. **SMOTE-NC (Nominal and Continuous):** Critical for financial datasets containing mixed feature types, handling continuous amounts while safely preserving discrete categorical variables (`Payment Format`, `Payment Currency`, `Receiving Currency`, `Bank ID`).
  - **Strict Rigor:** Applied **exclusively within the training partition** of each cross-validation fold (never on the validation/test fold) to avoid data leakage.
  - **Scientific Trade-Off Analysis:** We will systematically benchmark SMOTE against Class Weights and Under-Sampling, analyzing whether the predictive gain in Recall/PR-AUC offsets the increased training duration and energy consumption measured by `CodeCarbon`.

---

### 1.4 Cost-Sensitive Learning (*Class Weights*)
- **What it is:** Assigning loss weights inversely proportional to class frequencies during model optimization:
  $$w_1 = \frac{N}{2 \cdot N_1}, \quad w_0 = \frac{N}{2 \cdot N_0}$$
- **Why use it:**
  - **Zero Memory & Computation Overhead:** Penalizes minority class misclassifications mathematically without altering dataset size, memory footprint, or disk I/O.
  - **Native Support Across Course Models:** Directly supported by Logistic Regression (`class_weight='balanced'`), Naive Bayes (prior adjustment), Perceptron with adaptive margin updates, Decision Trees, and Random Forests.
  - **Sustainable Engineering (Criterion C):** Serves as our lean, low-carbon reference technique to contrast against data-expansion techniques like SMOTE.

---

### 1.5 Controlled Under-Sampling of Legitimate Transactions (Training Set Only)
- **What it is:** Selectively sub-sampling the majority class (`Is Laundering = 0`) exclusively within the training partition of each fold, while preserving the testing partition 100% untouched and realistic.
- **Why use it:**
  - **Massive Computational Efficiency:** Cuts training data size by 80% to 95%, accelerating convergence and significantly slashing CPU/GPU power consumption and $\text{CO}_2$ emissions tracked by `CodeCarbon`.
  - **Hybrid Resampling:** Can be paired with SMOTE (e.g., SMOTE + Random Under-Sampling) to achieve balanced class representation without excessively bloating the training volume.

---

### 1.6 Cascading Architecture (*Two-Step Learning*)
- **What it is:** A multi-tier inference pipeline:
  1. **Tier 1 (Fast Low-Tech Triage Filter):** A simple, ultra-lightweight linear model (L1 Logistic Regression or Shallow Decision Tree) evaluates 100% of transactions with near-zero energy consumption, discarding ~98% of obviously legitimate operations with ultra-high Recall.
  2. **Tier 2 (High-Precision Specialist):** Only the ambiguous/suspect ~2% are forwarded to a computationally heavier, high-capacity model (Random Forest, SMOTE-trained classifier, or Gradient Boosted Trees).
- **Why use it:**
  - **Prime Evidence for Sustainable Engineering (IS - Criterion C):** Cuts continuous inference energy demand by up to 95%. This directly validates the ADEME **"Efficacité"** and **"Sobriété"** scenarios required by the course evaluators.
  - **Production Standard:** Matches the established real-world AML industry architecture (Tier-1 Automated Screening followed by Tier-2 Deep Investigation).

---

### 1.7 Frontier Models as Benchmarks (*Balanced Random Forest / LightGBM*)
- **What it is:** Benchmarking the classical models taught in class against algorithms tailored specifically for imbalanced settings (*Balanced Random Forest* and *LightGBM* with `scale_pos_weight`).
- **Why use it:**
  - Provides an empirical performance ceiling (*upper bound*) while honoring the requirement to test all course-mandated techniques (fulfills slide 7: *"Possibilité d'utiliser d'autres méthodes"*).

---

## 2. What Will NOT Be Used (or Used with Strict Limitations) and WHY

### 2.1 Standard Global Accuracy
- **Status:** **Discarded as a decision metric.**
- **Why NOT to use it:** Obscures total classifier failure under 0.15% base rates. Retained only in the diagnostic overview to demonstrate to evaluators why it is fundamentally unsuited for fraud detection.

---

### 2.2 Unconstrained or Naive Over-Sampling (Over-sampling on Test Sets or Raw Categorical Blindness)
- **Status:** **Strictly Prohibited.**
- **Why NOT to use it:**
  - Running SMOTE before train/test splitting leaks test distribution information into the training phase, completely invalidating generalization error.
  - Applying standard continuous SMOTE blindly to one-hot or raw integer-encoded categorical identifiers produces meaningless float vectors (e.g., an invalid bank code like `3208.43`). SMOTE-NC must be utilized instead.

---

### 2.3 Standalone Unsupervised Anomaly Detection (*Isolation Forest / One-Class SVM*)
- **Status:** **Rejected as final standalone classifier; limited to feature extraction.**
- **Why NOT to use it:**
  - **Course Scope Breach:** Project guidelines (Slide 4) explicitly require a **"supervised classification"** problem utilizing target labels (`Is Laundering`).
  - **Domain Mismatch:** Statistical outliers are not necessarily criminal (e.g., rare corporate seasonal transfers), while sophisticated money laundering rings (*smurfing*) are deliberately structured to **mimic ordinary everyday retail banking**, circumventing purely unsupervised outlier detectors.
  - **Constructive Utility:** Outlier anomaly scores computed by an Isolation Forest can be ingested as an auxiliary numerical feature for the supervised models.

---

### 2.4 Random K-Fold Cross-Validation
- **Status:** **Discarded for performance validation.**
- **Why NOT to use it:** Randomly shuffling time-ordered transaction data introduces severe temporal leakage (*lookahead bias*), artificially inflating metrics and yielding models that collapse in live deployment.

---

## 3. Decision Matrix Summary

| Proposed Component | Project Decision | Technical & Pedagogical Rationale |
| :--- | :---: | :--- |
| **Temporal Sampling (*Time-Series Split*)** | ✅ **Adopt** | Prevents future-data leakage; reflects live banking environments. |
| **Metrics: PR-AUC, Recall, $F_2$, Recall@Precision** | ✅ **Adopt** | Reflects asymmetric regulatory and compliance cost of False Negatives. |
| **Synthetic Over-Sampling (SMOTE / Borderline / SMOTE-NC)** | ✅ **Adopt** | Expands minority decision space; compared systematically against weights & under-sampling. |
| **Class Weights (`balanced`)** | ✅ **Adopt** | Zero computational overhead; natively supported by course models. |
| **Under-Sampling (Train Set Only)** | ✅ **Adopt** | Accelerates training, improves separability, and slashes $\text{CO}_2$ emissions. |
| **Cascading Architecture (*Two-Step Learning*)** | ✅ **Adopt** | Key asset for Sustainable Engineering (IS / ADEME scenarios). |
| **Course Models (NB, LogReg, Perceptron, DT)** | ✅ **Adopt** | Core requirement of the Evaluation Rubric (Criterion B.2 - 8 points). |
| **Specialized Ensembles (Balanced RF, LightGBM)** | 🟡 **Benchmark Only** | Establishes the upper bound without replacing syllabus models. |
| **Unsupervised Anomaly Detection Alone** | ⚠️ **Feature Extractor Only** | Does not fulfill supervised classification requirements on its own. |
| **Standard Accuracy & Random K-Fold** | ❌ **Discarded** | Fundamentally flawed and misleading under extreme class rarity. |

---

## 4. Implementation Workflow

```mermaid
flowchart TD
    A["Purged Walk-Forward Temporal Split\n(Train on past -> Test on future)"] --> B["Resampling & Imbalance Strategies (Train Only):\n1. Baseline (Unweighted)\n2. Class Weights (balanced)\n3. Under-Sampling (Random/Tomek)\n4. Synthetic Over-Sampling (SMOTE / Borderline / SMOTE-NC)\n5. Hybrid (SMOTE + Under-Sampling)"]
    B --> C["Core ML01 Course Models:\n- Gaussian Naive Bayes / LDA\n- Logistic Regression (L1/L2)\n- Perceptron\n- Decision Trees"]
    C --> D["Specialized Frontier Models (Benchmark):\n- Balanced Random Forest\n- LightGBM"]
    C & D --> E["Two-Step Cascading Architecture:\nTier 1 Light Triage 98% -> Tier 2 Specialist 2%"]
    E --> F["CodeCarbon Monitoring\n(kWh, kg CO2 eq, CPU runtime across all strategies)"]
    F --> G["Multi-Metric Evaluation:\nPR-AUC, Recall, F2, Precision"]
    G --> H["Deliverables:\nA3 Poster (06/12) & HTML Notebook (16/12)"]
```
