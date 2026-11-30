# 🎮 Steam Market Intelligence

**Predicting commercial traction for 130K+ Steam games, from statistical EDA to a gradient-boosted benchmark**

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.0+-150458.svg)](https://pandas.pydata.org/)
[![CI](https://github.com/AshutoshTembhekar/steam-market-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/AshutoshTembhekar/steam-market-intelligence/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

🌐 **[Live Interactive Dashboard](https://ashutoshtembhekar.github.io/steam-market-intelligence/)**

[![Steam EDA dashboard: Lorenz curve and genre opportunity matrix](steam_eda_dashboard.png)](https://ashutoshtembhekar.github.io/steam-market-intelligence/)
*Click the image to open the interactive dashboard.*

---

## 📌 Summary

Steam lists **130,000+ titles**. Nearly **34% have zero reviews**, and over **81% never reach commercial traction** (defined here as 100 or more user reviews). Funding a game without evidence of demand is a high-risk bet.

This project analyses a **414 MB dataset (130,100 listings)** to:
1. **Measure platform inequality and consumer behaviour** with non-parametric statistics (Mann-Whitney U, Gini concentration, chi-square odds ratios).
2. **Find genre demand/supply mismatches** across primary genres.
3. **Predict traction from listing attributes** using a temporal out-of-time split. The best model (HistGradientBoosting) finds hits at **4.15x** the random rate in its top 10% of predictions.

---

## 📊 Key Findings

| Theme | Finding |
| :--- | :--- |
| **Winner-take-most** | Review engagement has a **Gini coefficient of 0.967**. The top **1% of titles capture 74.9% of all reviews**. |
| **Indie saturation** | Indie is **70.3% of supply** but only **46.3% of demand** (**0.66x** demand/supply ratio). |
| **Casual saturation** | Casual is **43.1% of supply** but **18.4% of demand** (**0.43x**, with a 15.2% hit rate). |
| **High-leverage niches** | **MMO (5.79x)**, **Action (1.63x)** and **RPG (1.48x)** have excess demand relative to listing volume (small genres are noisier; see the Limitations section). |
| **Multi-platform support** | Releasing on macOS or Linux as well as Windows raises the 100-review rate from **22.2% to 37.5%** (**odds ratio 2.10**, p < 0.001). |
| **Predictive power** | Using listing attributes only, **HistGradientBoosting** reaches **ROC-AUC 0.832** and **PR-AUC 0.563** (baseline 0.154), with **64.0% precision in the top 10%**. |

---

## 🖥️ Interactive Dashboard

Explore the results without installing anything: **[Launch the dashboard](https://ashutoshtembhekar.github.io/steam-market-intelligence/)**.

---

## 🛠 Data Pipeline

```mermaid
flowchart TD
    A["Raw Steam Catalog<br/>(130,100 listings)"] --> B["Defensive Schema Repair<br/>(40-column realignment)"]
    B --> C["Feature Engineering<br/>(platform flags, pricing and engagement ratios)"]
    C --> D["Statistical Analysis<br/>• Gini inequality (0.967)<br/>• Mann-Whitney U testing<br/>• Genre opportunity matrix"]
    C --> E["Temporal ML Split<br/>• Train: 2014–2020 (38,867)<br/>• Test: 2021–2022 (24,083)"]
    E --> F["Benchmark and Explainability<br/>• HistGradientBoosting (0.832 AUC)<br/>• Permutation importance"]

    classDef default fill:#1E293B,stroke:#38BDF8,stroke-width:1.5px,color:#F8FAFC;
    classDef highlight fill:#0F172A,stroke:#10B981,stroke-width:2px,color:#FFFFFF;
    class A,B,C default;
    class D,E,F highlight;
```

### Data quality fixes
* **CSV schema realignment:** an unquoted `DiscountDLC` count in some raw rows shifted fields past the `Price` column. The pipeline detects and realigns these rows.
* **Inactive-record screening:** filtered non-commercial records, demos and internal playtests (19.56% had "0 - 0" estimated owners; the Movies media field was 100% missing).
* **Mature cohort:** modelling uses 2014–2022 releases (N = 62,950) so that games have had time to collect reviews. This reduces, but does not eliminate, the bias from newer games having fewer reviews (see Limitations).

---

## 📈 Statistical Analysis

### 1. Market concentration (Lorenz curve)
Review counts are extremely skewed (skewness = +175.21, kurtosis = 44,177.10), so means, standard deviations and t-tests are unreliable. Engagement inequality is measured with the Lorenz curve and Gini coefficient:

$$\text{Gini} = 1 - 2\int_{0}^{1} L(p)\,dp = 0.967$$

[![Lorenz curve and statistical EDA](steam_eda_dashboard.png)](https://github.com/AshutoshTembhekar/steam-market-intelligence/blob/main/steam_eda_dashboard.png)

### 2. Hypothesis tests

| Question | Test | Result |
| :--- | :--- | :--- |
| Do free-to-play games get more reviews than paid games? | Two-sided Mann-Whitney U on review counts | p = 1.34 × 10⁻¹⁵⁴. **Probability of superiority = 0.421**: a random free game has a 42.1% chance of out-reviewing a random paid game (ties count half). |
| Does multi-platform release improve traction? | Chi-square test, 2+ operating systems vs Windows-only | **Odds ratio = 2.10**, p < 0.001. |

With N in the tens of thousands almost any difference is "significant", so read the **effect sizes** (probability of superiority, odds ratio), not the p-values.

---

## 🤖 Predictive Benchmark

**Question:** can we predict whether a listing reaches **commercial traction (100 or more total reviews)** from listing attributes such as localization depth, achievements, media count and cloud support?

### Temporal holdout (no random shuffling)

| Split | Releases | N | Hit rate |
| :--- | --- | --- | --- |
| Train | 2014–2020 | 38,867 | 32.4% |
| Test | 2021–2022 | 24,083 | 15.4% |

### Model comparison (test set)

| Model | ROC-AUC | PR-AUC (baseline 0.154) | Precision @ top 10% | Lift @ top 10% |
| :--- | --- | --- | --- | --- |
| Logistic Regression (L2) | 0.780 | 0.397 | 49.7% | 3.22x |
| **HistGradientBoosting** | **0.832** | **0.563** | **64.0%** | **4.15x** |

[![ROC, precision-recall and permutation-importance charts](steam_model_benchmark.png)](https://github.com/AshutoshTembhekar/steam-market-intelligence/blob/main/steam_model_benchmark.png)

### Top predictors (permutation importance on the test set)

| Rank | Feature | Importance | Possible interpretation |
| :--- | --- | --- | --- |
| 1 | `n_languages` | +0.0830 ± 0.0028 | Wider language coverage means a larger addressable market |
| 2 | `n_achievements` | +0.0284 ± 0.0020 | Progression and completion loops |
| 3 | `has_steam_cloud` | +0.0230 ± 0.0003 | Possible marker of production polish |
| 4 | `desc_len` | +0.0134 ± 0.0006 | Store-page effort |
| 5 | `n_screenshots` | +0.0123 ± 0.0008 | Store-page richness |

*Interpretations are hypotheses. Importance shows what the model uses, not what causes success.*

---

## 💡 What the Data Suggests

These are patterns worth testing, not proven causes.
1. **Genre crowding matters.** Casual titles are 43.1% of supply but 18.4% of demand, and indie titles are 70.3% of supply but 46.3% of demand. Action and RPG show relatively more demand per listing.
2. **Localization is the strongest predictor.** `n_languages` has the largest importance in the model, ahead of achievements and store-page assets.
3. **Platform and feature completeness go with higher traction.** Multi-platform games have 2.10x the odds of reaching 100 reviews, and Steam Cloud and achievements rank among the top features.

---

## ⚠️ Limitations & How to Read These Results

* **Reviews are a proxy for sales.** The 100-review threshold is a convention; results should be checked at other thresholds (e.g. 50 and 500).
* **Features come from a dataset snapshot, not from launch day.** Languages, achievements and screenshots can be added after a game succeeds, so "pre-launch" accuracy may be optimistic, especially for `n_languages`.
* **Newer games have had less time to collect reviews.** The test hit rate (15.4%) is half the training rate (32.4%), which reflects both censoring and market change.
* **Prediction is not causation.** Importance scores and odds ratios do not show that changing a feature would change outcomes.
* **Small genres are noisy.** Ratios such as MMO 5.79x rest on few listings; check supply counts before acting on them.
* **Large N inflates significance.** Focus on effect sizes.

---

## 🗂 Repository Structure

```mermaid
flowchart TD
    A["steam-market-intelligence/"]
    A --> B[".github/workflows/"]
    B --> B1["ci.yml"]
    A --> C["docs/"]
    C --> C1["Interactive HTML dashboard"]
    A --> D["tests/"]
    D --> D1["test_pipeline.py"]
    A --> E["steam_eda.py"]
    A --> F["steam_ml_benchmark.py"]
    A --> G["steam_eda_dashboard.png"]
    A --> H["steam_model_benchmark.png"]
    A --> I["Dockerfile"]
    A --> J["docker-compose.yml"]
    A --> K["requirements.txt"]
    A --> L["LICENSE"]
    A --> M[".gitignore"]
    A --> N["README.md"]
```

| File | Description |
| :--- | :--- |
| `steam_eda.py` | Data audit, 40-column schema repair, non-parametric tests and Lorenz curve |
| `steam_ml_benchmark.py` | Feature engineering, temporal split and Logistic Regression / HistGradientBoosting benchmark |
| `steam_eda_dashboard.png` | EDA figure: Lorenz curve and genre opportunity matrix |
| `steam_model_benchmark.png` | ROC, precision-recall and permutation-importance charts |
| `docs/` | Interactive HTML dashboard (served with GitHub Pages) |
| `tests/` | Automated tests, run by GitHub Actions |
| `Dockerfile` & `docker-compose.yml` | Containerized environment for reproducible runs |

---

## ⚡ Quickstart

**Option A — Local Python Setup**
```bash
git clone [https://github.com/AshutoshTembhekar/steam-market-intelligence.git](https://github.com/AshutoshTembhekar/steam-market-intelligence.git)
cd steam-market-intelligence
pip install -r requirements.txt
```

**Option B — Reproducible Docker Run**
```bash
docker compose run --rm analytics pytest -v
docker compose run --rm analytics python steam_eda.py
```

**Run the analysis (requires `games.csv` in the project root)**
```bash
python steam_eda.py            # EDA, schema repair, statistical tests, Lorenz curve
python steam_ml_benchmark.py   # temporal split, model benchmark, permutation importance
```

---

## 📦 Dataset & Licence

* **Source:** [130K+ Steam Games Dataset (Kaggle)](https://www.kaggle.com/datasets/sibamsamanta07/130k-steam-games-prices-tags-reviews-ccu) / [FronkonGames Steam Games Snapshot (Hugging Face)](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) (130,100 listings, ~414 MB).
* **Setup:** Because the raw CSV exceeds GitHub's 100 MB file limit, download the dataset and place `games.csv` directly in the repository root (`steam-market-intelligence/games.csv`) before running `steam_eda.py` or `steam_ml_benchmark.py`.
* **Licence:** Released under the [MIT License](LICENSE).

---

## 👤 Author

**Ashutosh Tembhekar**, Data Analytics Specialist  
[GitHub](https://github.com/AshutoshTembhekar) | [LinkedIn](https://www.linkedin.com/in/ashutoshtembhekar/)