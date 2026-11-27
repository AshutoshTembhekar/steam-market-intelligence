
# 🎮 Steam Market Intelligence: Commercial Traction Prediction & Non-Parametric Modeling

> **Can pre-launch Steam store attributes help identify games with a higher likelihood of commercial traction?**
>
> An exploratory, statistical and predictive analytics project analyzing 130,100 Steam game listings to investigate market concentration, genre-level supply-demand imbalances, and pre-launch signals associated with commercial traction.

---

## 📌 Executive Summary

Steam's game catalog is highly competitive, with a large proportion of titles receiving limited player engagement. For independent developers, publishers, and market analysts, understanding the factors associated with commercial traction can help inform product positioning, market research and launch strategy.

This project analyzes **130,100 Steam game listings (~414 MB dataset)** using exploratory data analysis, non-parametric statistical testing and predictive modeling.

The analysis focuses on three objectives:

- **Market structure:** Quantify the concentration of player engagement across the Steam catalog.
- **Genre opportunity analysis:** Compare catalog supply against review-based demand across genres.
- **Predictive benchmarking:** Evaluate whether pre-launch store attributes can help identify games likely to reach a defined traction threshold.

Commercial traction is defined as reaching **100 or more user reviews**.

### Key Results

| Metric | Result |
|---|---:|
| Games analyzed | 130,100 |
| Mature release cohort (2014–2022) | 62,950 |
| Review concentration (Gini coefficient) | 0.967 |
| Reviews captured by top 1% of titles | 74.9% |
| Indie catalog share | 70.3% |
| Indie review-demand share | 46.3% |
| HistGradientBoosting ROC-AUC | 0.832 |
| HistGradientBoosting PR-AUC | 0.563 |
| Precision at top 10% ranked predictions | 64.0% |
| Lift at top 10% ranked predictions | 4.15x |

---

## 📊 Key Findings

### 1. Steam exhibits extreme engagement concentration

- The review-based Gini coefficient is **0.967**, indicating highly concentrated player engagement.
- The top 1% of titles account for **74.9% of total reviews**.
- The bottom 80% of titles receive comparatively little review engagement.

This highlights the highly unequal distribution of attention across the platform.

### 2. Indie and Casual categories face supply-demand imbalance

| Segment | Catalog Supply Share | Review Demand Share | Demand/Supply Ratio |
|---|---:|---:|---:|
| Indie | 70.3% | 46.3% | 0.66x |
| Casual | 43.1% | 18.4% | 0.43x |

The Indie and Casual segments represent substantial portions of the catalog, but their shares of review activity are comparatively smaller.

Casual titles also exhibited a **15.2% commercial traction rate** under the project's defined threshold.

### 3. Some genres show higher review demand relative to supply

| Genre | Demand/Supply Ratio |
|---|---:|
| MMO | 5.79x |
| Action | 1.63x |
| RPG | 1.48x |

These ratios describe the distribution of review engagement relative to catalog representation. They should not be interpreted as guaranteed market opportunities or future profitability.

### 4. Multi-platform games show higher observed traction rates

| Release Category | Traction Rate |
|---|---:|
| Windows-only | 22.2% |
| Multi-platform (2+ operating systems) | 37.5% |

- Observed odds ratio: **2.10**

Games supporting multiple operating systems exhibited higher observed traction rates than Windows-only titles in this analysis.

This is an observational association and does not establish that additional platform support independently causes higher traction.

### 5. Pre-launch attributes provide predictive signal

The HistGradientBoosting model achieved:

- **ROC-AUC:** 0.832
- **PR-AUC:** 0.563
- **Precision at top 10%:** 64.0%
- **Lift at top 10%:** 4.15x

The model ranked games using pre-launch listing attributes, evaluated against a later release cohort.

---

## 🛠️ Data Architecture & Analytical Workflow

```mermaid
flowchart TD
    A["Raw Steam Catalog<br/>130,100 Listings"] --> B["Data Audit & Schema Repair<br/>40-Column Realignment"]
    B --> C["Cleaning & Feature Engineering<br/>Platform, Pricing & Engagement Features"]

    C --> D["Exploratory & Statistical Analysis<br/>Gini, Non-Parametric Tests,<br/>Genre Opportunity Analysis"]

    C --> E["Temporal Model Evaluation<br/>Train: 2014–2020<br/>Test: 2021–2022"]

    E --> F["Model Benchmarking<br/>Logistic Regression<br/>Histogram Gradient Boosting"]

    F --> G["Model Evaluation & Interpretation<br/>ROC-AUC, PR-AUC,<br/>Precision@10%, Permutation Importance"]
```

### Workflow

1. Audited raw catalog structure and data quality.
2. Repaired structural inconsistencies in the CSV schema.
3. Cleaned and screened catalog records.
4. Engineered analytical features.
5. Conducted exploratory and statistical analyses.
6. Evaluated genre-level supply and review-demand distributions.
7. Built a temporally separated predictive modeling pipeline.
8. Benchmarked classification models.
9. Evaluated model ranking performance and permutation feature importance.

---

## 🧹 Data Quality & Preparation

### Structural Data Repair

The original dataset contained a CSV schema inconsistency involving the `DiscountDLC` field, resulting in column misalignment beyond the `Price` column in affected records.

A defensive schema-repair process was implemented to realign affected records against the expected 40-column structure.

### Catalog Screening

The analysis screened catalog records to reduce the influence of non-commercial entries, demos and internal playtest records where identifiable.

The dataset also contained records with incomplete or unavailable metadata.

### Cohort Selection

A release cohort covering **2014–2022 (N = 62,950)** was used for the mature-cohort analysis.

This time window was selected to focus on releases with a more comparable opportunity to accumulate reviews, while recognizing that release age alone does not eliminate survival, selection or exposure-related biases.

---

## 📈 Exploratory Data Analysis & Statistical Analysis

### 1. Review Concentration & Market Inequality

Player review activity is highly skewed, with a small proportion of games receiving a disproportionately large share of reviews.

The analysis evaluated market concentration using the Lorenz curve and Gini coefficient.

| Metric | Value |
|---|---:|
| Review distribution skewness | 175.21 |
| Review distribution kurtosis | 44,177.10 |
| Gini coefficient | 0.967 |
| Reviews captured by top 1% | 74.9% |

The concentration analysis illustrates how unevenly review engagement is distributed across the catalog.

![Steam Market EDA Dashboard](steam_eda_dashboard.png)

### 2. Paid vs Free-to-Play Engagement

**Statistical test:** Two-sided Mann-Whitney U test.

The comparison examined review-volume distributions between paid and free-to-play games.

| Analysis | Result |
|---|---|
| Statistical test | Mann-Whitney U |
| Test statistic reported | 1.34 × 10⁻¹⁵⁴ |
| Probability of superiority (free games) | 0.421 |

The reported probability of superiority indicates that a randomly selected free game has a 0.421 probability of exceeding a randomly selected paid game in the comparison used, subject to the direction and implementation of the statistic.

The analysis also found higher median sustained review engagement among paid titles compared with uncurated free titles.

These results reflect observed differences in review engagement distributions, not differences in profitability or causal pricing effects.

### 3. Multi-Platform Reach & Commercial Traction

The analysis compared games supporting multiple operating systems against Windows-only releases.

| Metric | Result |
|---|---:|
| Windows-only traction rate | 22.2% |
| Multi-platform traction rate | 37.5% |
| Observed odds ratio | 2.10 |

The association was statistically significant in the original analysis.

The odds ratio represents an observed association between platform availability and traction classification. It does not isolate the effect of platform availability from other potential confounding factors.

---

## 🤖 Predictive Machine Learning

### Problem Definition

Predict whether a Steam game listing will reach **100 or more user reviews**, using available pre-launch listing attributes.

This is framed as a binary classification and ranking problem.

### Temporal Holdout Strategy

A temporal holdout was used to evaluate performance on later releases.

| Dataset | Release Period | Sample Size | Traction Rate |
|---|---|---:|---:|
| Training | 2014–2020 | 38,867 | 32.4% |
| Testing | 2021–2022 | 24,083 | 15.4% |

This approach evaluates the models on a later release period rather than relying solely on a random split.

### Models Benchmarked

- Logistic Regression with L2 regularization
- Histogram Gradient Boosting Classifier

### Model Performance

| Model | ROC-AUC | PR-AUC | Precision @ Top 10% | Lift @ Top 10% |
|---|---:|---:|---:|---:|
| Logistic Regression (L2) | 0.780 | 0.397 | 49.7% | 3.22x |
| HistGradientBoosting | **0.832** | **0.563** | **64.0%** | **4.15x** |

The testing cohort had a traction prevalence of 15.4%, which serves as the precision-ranking baseline.

### Model Interpretation

Permutation feature importance was calculated on the test set.

| Feature | Importance (Mean) | Std. |
|---|---:|---:|
| `n_languages` | 0.0830 | 0.0028 |
| `n_achievements` | 0.0284 | 0.0020 |
| `has_steam_cloud` | 0.0230 | 0.0003 |
| `desc_len` | 0.0134 | 0.0006 |
| `n_screenshots` | 0.0123 | 0.0008 |

The importance scores reflect the decrease in model performance associated with permuting each feature under the evaluation procedure.

They indicate predictive relevance within this dataset and model, not causality or direct measures of feature-level commercial impact.

![Steam Model Benchmark](steam_model_benchmark.png)

---

## 💡 Business Interpretation

The analysis suggests several directions worth investigating further for game developers and publishers.

### 1. Evaluate genre positioning against catalog competition

Indie and Casual titles represent large proportions of Steam listings but smaller proportions of review activity.

Developers may benefit from examining genre-specific competition, positioning and audience differentiation before committing resources to a concept.

### 2. Investigate localization strategy

Language count was the most influential feature in the permutation importance analysis.

Localization coverage may be worth evaluating as part of market expansion and store-page planning. However, this analysis does not establish that localization alone causes higher traction.

### 3. Evaluate platform support as part of launch planning

Multi-platform titles displayed higher observed traction rates than Windows-only titles.

Platform support may be a useful factor to investigate alongside genre, production scope, audience and development cost, rather than treating the observed odds ratio as an expected causal return.

### 4. Treat store-page attributes as predictive signals

Features such as language count, achievements, Steam Cloud support, description length and screenshot count contributed to predictive performance.

These features can help identify patterns associated with traction in historical data, but they should not be treated as independent levers guaranteeing commercial success.

---

## 🗂️ Repository Structure

| File | Description |
|---|---|
| `steam_eda.py` | Data auditing, schema repair, exploratory analysis, statistical tests and visualization generation |
| `steam_ml_benchmark.py` | Feature engineering, temporal evaluation and model benchmarking |
| `steam_eda_dashboard.png` | EDA, market concentration and genre analysis visualizations |
| `steam_model_benchmark.png` | Model evaluation and feature importance visualizations |
| `README.md` | Project documentation and analytical findings |

---

## ⚡ Reproducibility & Quickstart

### Requirements

- Python 3.10+
- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- seaborn

### 1. Clone the repository

```bash
git clone https://github.com/AshutoshTembhekar/steam-market-intelligence.git
cd steam-market-intelligence
```

### 2. Install dependencies

```bash
pip install pandas numpy scipy matplotlib seaborn scikit-learn
```

### 3. Run exploratory data analysis

```bash
python steam_eda.py
```

### 4. Run model benchmarking

```bash
python steam_ml_benchmark.py
```

---

## ⚠️ Limitations

- **Review count as a proxy:** User reviews approximate engagement but are not actual sales, revenue, profit or player counts.
- **Observational analysis:** Associations between listing attributes and traction do not establish causal effects.
- **Data coverage:** Missing, incomplete or inconsistent catalog attributes may affect findings.
- **Temporal differences:** Market conditions, platform dynamics and competition can change across release periods.
- **Survival and selection effects:** Cohort filtering cannot fully eliminate bias related to game availability, listing survival or release age.
- **Prediction vs decision-making:** Model rankings are analytical signals, not guarantees of commercial success.
- **Historical feature availability:** The pre-launch framing depends on features being available at prediction time. Their real-world availability and timing should be independently verified before deployment.

---

## 🧰 Tech Stack

- **Python** — Analytical workflow and model development
- **Pandas & NumPy** — Data manipulation and feature engineering
- **SciPy** — Statistical testing
- **Scikit-learn** — Classification, model evaluation and permutation importance
- **Matplotlib & Seaborn** — Visualization

---

## 👤 Author

**Ashutosh Dhananjay Tembhekar**

Data Analytics | Statistical Analysis | Predictive Modeling

[LinkedIn](https://www.linkedin.com/in/ashutoshtembhekar/)

---

*This project is an analytical study of Steam's commercial engagement patterns and predictive signals. Findings are descriptive and predictive in nature and should not be interpreted as causal business guarantees.*
