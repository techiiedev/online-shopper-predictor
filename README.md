<div align="center">

# 🛒 ShopSmart — Online Shopper Purchase Intent Predictor

**An end-to-end Machine Learning classification solution and interactive Streamlit web application engineered to predict e-commerce visitor purchase intent (`Revenue`) in real time.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://online-shopper-intent-predictor.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)

[**Explore Live App**](https://online-shopper-intent-predictor.streamlit.app/) · [**Report Bug**](https://github.com/YOUR_USERNAME/online-shopper-predictor/issues) · [**Request Feature**](https://github.com/YOUR_USERNAME/online-shopper-predictor/issues)

</div>

---

## 📑 Table of Contents

- [Executive Summary & Key Highlights](#-executive-summary--key-highlights)
- [Problem Statement](#-problem-statement)
- [Tech Stack & Requirements](#-tech-stack--requirements)
- [Dataset Description](#-dataset-description-shop_smart_ecommercecsv)
- [Exploratory Data Analysis & Visual Insights](#-exploratory-data-analysis--visual-insights)
- [Model Training, Pruning & Evaluation](#-model-training-pruning--evaluation)
- [Feature Importances & Business Rules](#-top-10-feature-importances--decision-rules)
- [Production Pipeline Architecture](#-production-pipeline-architecture)
- [Project Structure](#-project-structure)
- [Installation & Local Setup](#-run-locally)
- [Final Verdict & Future Roadmap](#-final-verdict--future-roadmap)
- [Contributing & License](#-contributing--license)
- [Author & Acknowledgements](#-author--acknowledgements)

---

## ⚡ Executive Summary & Key Highlights

| Metric | Project Benchmark | Achieved Performance (`prunned_dt`) | Status |
| :--- | :---: | :---: | :---: |
| **Test F1-Score (Buyers)** | `0.5500` | **`0.6566`** | ✅ **+10.66% above target** |
| **Test ROC-AUC** | — | **`0.9081`** | ✅ Strong discrimination |
| **Test Accuracy** | — | **`89.86%`** | ✅ High generalization |
| **Model Complexity** | Depth 24 / 812 Leaves | **Depth 7 / 30 Leaves** | ✅ 96.3% fewer leaves |

- **Business-Ready Interpretability:** Transforms raw session logs into concise, human-readable decision rules for marketing automation.
- **Leak-Free Production Pipeline:** Encapsulates preprocessing, infrequent category grouping, and inference inside a single serialized `joblib` artifact.
- **Interactive Deployment:** Deployed live on Streamlit Community Cloud for real-time probability scoring and scenario testing.

---

## 📌 Problem Statement

An e-commerce company, **ShopSmart**, wants to better understand the behavior of visitors browsing its online store. Every day, thousands of users navigate through product pages, spend varying amounts of time on the website, and interact differently with content. Currently, the company cannot accurately predict which visitors are likely to complete a purchase, leading to inefficient marketing spend and lost revenue opportunities.

To address this challenge, ShopSmart collected data from **12,330 individual user sessions** over a one-year period (each representing a unique visitor to prevent user-specific bias across campaigns and seasonal events).

- **Objective:** Build an interpretable **Decision Tree-based classification model** to predict purchase likelihood (`Revenue`) from session behavior.
- **Evaluation Strategy:** Because the dataset is imbalanced (**84.5%** non-buyers vs. **15.5%** buyers), model selection prioritizes the **F1-Score**, evaluated via stratified cross-validation to surpass the **`0.55`** project benchmark.

---

## 🛠️ Tech Stack & Requirements

### Core Technologies
- **Language:** Python 3.11+
- **Data Manipulation & Computing:** `pandas`, `numpy`
- **Statistical Testing:** `scipy` (`scipy.stats` — Mann-Whitney U & Chi-Square tests)
- **Machine Learning & Pipelines:** `scikit-learn==1.6.1` (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `DecisionTreeClassifier`, `GridSearchCV`, `StratifiedKFold`)
- **Visualization:** `matplotlib`, `seaborn`
- **Model Serialization:** `joblib`
- **Web App & Cloud Deployment:** `streamlit`

### `requirements.txt`
```text
streamlit
pandas
numpy<2
scikit-learn==1.6.1
joblib
```

---

## 📂 Dataset Description (`shop_smart_ecommerce.csv`)

The dataset comprises **12,330 rows** and **18 columns** (10 numerical features, 7 categorical/boolean features, and 1 binary target variable):

| Feature Name | Type | Description |
| :--- | :---: | :--- |
| **`Administrative`** | Numerical | Number of pages visited related to account management (login, profile, etc.) |
| **`Administrative_Duration`** | Numerical | Total time (in seconds) spent on administrative pages |
| **`Informational`** | Numerical | Number of informational pages visited (FAQ, policies, etc.) |
| **`Informational_Duration`** | Numerical | Total time (in seconds) spent on informational pages |
| **`ProductRelated`** | Numerical | Number of product-related pages visited |
| **`ProductRelated_Duration`** | Numerical | Total time (in seconds) spent on product-related pages |
| **`BounceRates`** | Numerical | Percentage of visitors who leave the site after viewing only one page |
| **`ExitRates`** | Numerical | Percentage of exits from a specific page |
| **`PageValues`** | Numerical | Average value of pages visited before completing a transaction |
| **`SpecialDay`** | Numerical | Closeness of the visit date to a special day (e.g., Valentine's Day, Mother's Day) |
| **`Month`** | Categorical | Month of the visit (`Feb`, `Mar`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov`, `Dec`) |
| **`OperatingSystems`** | Categorical (ID) | Operating system used by the visitor (encoded ID) |
| **`Browser`** | Categorical (ID) | Browser used by the visitor (encoded ID) |
| **`Region`** | Categorical (ID) | Geographic region of the visitor (encoded ID) |
| **`TrafficType`** | Categorical (ID) | Source of traffic (e.g., direct, referral, ads — encoded ID) |
| **`VisitorType`** | Categorical | Type of visitor (`Returning_Visitor`, `New_Visitor`, `Other`) |
| **`Weekend`** | Boolean / Binary | Whether the visit occurred on a weekend (`0` = No, `1` = Yes) |
| **`Revenue`** *(Target)* | Binary | Whether the visitor completed a purchase (`0` = False, `1` = True) |

---

## 🔍 Exploratory Data Analysis & Visual Insights

### 1. Target Imbalance, Exit Rates & Conversion Trends
![EDA Overview Charts](assets/eda_overview_charts.png)

- **Class Imbalance:** Only **15.5%** of sessions convert into purchases (`Revenue = 1`), necessitating `stratify=y` during train/test splitting and `StratifiedKFold` cross-validation.
- **Exit Rate Separation:** Purchasing sessions exhibit a substantially lower median `ExitRates` (~`0.017`) compared to non-purchasing sessions (~`0.029`).
- **Visitor Behavior:** `New_Visitor` sessions convert at **~24.9%**, nearly double the conversion rate of `Returning_Visitor` sessions (**~13.9%**).
- **Seasonality:** Conversion climbs steadily from February (~`1.6%`) to a peak in **November (~`25.3%`)** driven by holiday shopping.

### 2. `PageValues` Skewness & Feature Correlations
![PageValues and Correlation Matrix](assets/pagevalues_and_correlation.png)

- **Strongest Positive Predictor:** `PageValues` shows the highest linear correlation with `Revenue` (**`+0.49`**). Once `PageValues` exceeds ~15–20, buyers heavily outnumber non-buyers.
- **Multicollinearity Check:** `BounceRates` and `ExitRates` are strongly correlated (**`0.91`**), while both correlate negatively with `Revenue` (`-0.15` and `-0.21`).
- **Statistical Validation:** Mann-Whitney U tests ($p < 0.05$) and Chi-Square tests ($p < 0.05$) confirmed that behavioral metrics (`PageValues`, `ExitRates`, `ProductRelated_Duration`) and categorical segments (`Month`, `VisitorType`, `TrafficType`) have statistically significant relationships with `Revenue`.

---

## 🌳 Model Training, Pruning & Evaluation

### 1. Before Pruning: Severe Overfitting (`full_tree_model`)
![Unpruned Tree Evaluation](assets/unpruned_tree_evaluation.png)

- An unconstrained `DecisionTreeClassifier` grew to a depth of **24** with **812 leaves**, achieving **100.00% Training Accuracy** (`F1 = 1.0000`) but dropping to **86.25% Test Accuracy** (`Test F1 = 0.5510`, `Test ROC-AUC = 0.7327`), memorizing training noise rather than learning generalizable patterns.

### 2. Hyperparameter Tuning (Pre-Pruning + Post-Pruning)
Using `GridSearchCV` across 5-fold `StratifiedKFold` optimized for **F1-Score**, both pre-pruning and cost-complexity post-pruning parameters were tuned:
- `max_depth = 7`
- `min_samples_split = 100`
- `min_samples_leaf = 20`
- `ccp_alpha = 0.00027`

### 3. Before vs. After Pruning Comparison
![Pruned Tree Evaluation](assets/pruned_tree_evaluation.png)
![Pruned Confusion Matrix](assets/dt_confusion_matrix.png)
![Before vs After Pruning](assets/before_vs_after_pruning.png)

| Metric | Before Pruning (`full_tree_model`) | After Pruning (`prunned_dt`) | Improvement / Impact |
| :--- | :---: | :---: | :--- |
| **Train Accuracy** | `1.0000` | `0.9123` | Eliminated training memorization |
| **Test Accuracy** | `0.8625` | **`0.8986`** | **+3.61%** gain on unseen data |
| **Test Precision (Class 1)** | `0.5576` | **`0.6908`** | **+13.32%** fewer false purchase alarms |
| **Test Recall (Class 1)** | `0.5445` | **`0.6257`** | **+8.12%** more actual buyers captured |
| **Test F1-Score (Class 1)** | `0.5510` | **`0.6566`** | **+10.56%** (surpasses `0.55` benchmark) |
| **Test ROC-AUC** | `0.7327` | **`0.9081`** | **+17.54%** discrimination leap |
| **Tree Depth** | `24` | **`7`** | 70.8% shallower, highly interpretable |
| **Number of Leaves** | `812` | **`30`** | 96.3% fewer leaves, compact rules |

---

## 🏆 Top 10 Feature Importances & Decision Rules

![Feature Importance](assets/pruned_dt_feature_importance.png)
![Visual Decision Rules](assets/pruned_dt_visual_rules.png)

| Rank | Feature | Gini Importance | Behavioral Takeaway |
| :---: | :--- | :---: | :--- |
| **1** | **`PageValues`** | **`0.7799`** | Dominant root split; accounts for ~78% of predictive power |
| **2** | **`BounceRates`** | **`0.0736`** | High single-page exit rates strongly signal non-purchase |
| **3** | **`Month_Nov`** | **`0.0367`** | Captures peak November / Black Friday shopping intent |
| **4** | **`ProductRelated_Duration`** | **`0.0330`** | Longer product browsing time increases conversion odds |
| **5** | **`Administrative`** | **`0.0278`** | Account/checkout page visits indicate active purchase steps |
| **6** | **`ProductRelated`** | **`0.0164`** | Volume of product pages viewed |
| **7** | **`ExitRates`** | **`0.0138`** | Page-level exit friction reduces conversion |
| **8** | **`Administrative_Duration`** | **`0.0093`** | Time spent managing account/checkout details |
| **9** | **`Month_Mar`** | **`0.0064`** | Early-spring seasonal conversion shift |
| **10** | **`Month_Sep`** | **`0.0030`** | Early-autumn shopping trend |

> *Note: The complete 7-level pruned tree diagram is archived at `assets/pruned_decision_tree.png`.*

---

## ⚙️ Production Pipeline Architecture

To prevent data leakage and streamline frontend-to-backend inference, all preprocessing and modeling steps are encapsulated inside a single serialized `scikit-learn` `Pipeline` (`shopper_intent_pipeline.joblib`):

1. **`ColumnTransformer` (`text_ohe`):** Applies `OneHotEncoder(handle_unknown='ignore')` to `VisitorType` and `Month`.
2. **`ColumnTransformer` (`id_ohe`):** Applies `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50)` to nominal integer IDs (`TrafficType`, `Browser`, `OperatingSystems`, `Region`), preventing high-cardinality overfitting.
3. **`remainder='passthrough'`:** Passes all 11 continuous metrics and binary `Weekend` directly to the classifier.
4. **`DecisionTreeClassifier`:** Executes inference using the optimal `GridSearchCV` pruning hyperparameters.

---

## 📁 Project Structure

```text
online-shopper-predictor/
├── assets/
│   ├── before_vs_after_pruning.png      # Side-by-side metric & ROC comparison
│   ├── dt_confusion_matrix.png          # Pruned model test confusion matrix
│   ├── eda_overview_charts.png          # Target imbalance, ExitRates, Visitor & Month plots
│   ├── pagevalues_and_correlation.png   # Skewed PageValues KDE & correlation heatmap
│   ├── pruned_decision_tree.png         # Full 7-level pruned decision tree diagram
│   ├── pruned_dt_feature_importance.png # Top 10 feature importances bar chart
│   ├── pruned_dt_visual_rules.png       # Top 3 decision levels for business interpretation
│   ├── pruned_tree_evaluation.png       # Post-pruning confusion matrix, generalization & ROC
│   └── unpruned_tree_evaluation.png     # Pre-pruning overfitting diagnostics
├── notebooks/
│   ├── shop_smart_ecommerce.ipynb       # EDA, hypothesis testing, GridSearchCV & diagnostics
│   └── shop_smart_ecom_pipeline.ipynb   # End-to-end production Pipeline & joblib export
├── .gitignore                           # Excludes virtual environments & cache files
├── app.py                               # Interactive Streamlit web application
├── model_metadata.json                  # Feature schema & dropdown values for UI
├── README.md                            # Complete project documentation
├── requirements.txt                     # Pinned dependencies (scikit-learn==1.6.1, numpy<2)
├── shop_smart_ecommerce.csv             # Raw dataset (12,330 sessions)
└── shopper_intent_pipeline.joblib       # Trained end-to-end Pipeline artifact
```

---

## 🚀 Run Locally

### Prerequisites
- Python **3.11+** installed
- `git` CLI installed

### Step-by-Step Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/online-shopper-predictor.git
   cd online-shopper-predictor
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```
   The application will open automatically in your browser at `http://localhost:8501`.

---

## 🏁 Final Verdict & Future Roadmap

### Current Verdict (Single Decision Tree Baseline)
As a standalone single-tree model, **`prunned_dt` delivers strong, production-ready performance** for ShopSmart:
- It beats the project's **`0.55` F1-Score benchmark** by more than **10.6 percentage points (`0.6566`)** while achieving a **`0.9081` ROC-AUC** and **89.86% test accuracy**.
- Reducing tree depth from **24 → 7** and leaves from **812 → 30** eliminated severe overfitting while giving ShopSmart's marketing team **transparent, human-readable business rules** (centered around `PageValues`, `BounceRates`, `Month_Nov`, and `ProductRelated_Duration`) that can immediately trigger targeted discounts or exit-intent popups.
- **Current Limitation:** Because a single Decision Tree makes axis-aligned splits and relies heavily on `PageValues` (`77.99%` importance), **Recall on buyers (`0.6257`)** still leaves ~37% of potential purchasers undetected—particularly early in a session before `PageValues` accumulates.

### Future Improvements (Next Versions)
To push F1-Score (`0.6566` → `0.72+`) and Buyer Recall even higher in future updates:
1. **Ensemble Tree Models (Random Forest, XGBoost, LightGBM):** Combining hundreds of trees will reduce variance, capture subtle interactions across `ExitRates`, `ProductRelated_Duration`, and `VisitorType`, and improve minority-class recall without sacrificing precision.
2. **Domain Feature Engineering:** Add interaction ratios such as `Avg_Time_Per_Product_Page = ProductRelated_Duration / (ProductRelated + 1)`, `Total_Pages_Visited`, and `Bounce_to_Exit_Ratio` to help models detect high-intent shoppers even when `PageValues == 0`.
3. **Class Imbalance & Threshold Tuning:** Experiment with `class_weight='balanced'`, **SMOTE** (applied strictly inside training folds), and **Precision-Recall threshold optimization** (lowering the classification cutoff from `0.50` to `~0.35`) so ShopSmart can tune the trade-off between marketing coupon cost and captured conversions.
4. **SHAP Explainability in Streamlit:** Integrate `SHAP` force/waterfall plots into `app.py` so marketing analysts can see *why* each individual shopper received their exact purchase probability score.

---

## 🤝 Contributing & License

### Contributing
Contributions, issues, and feature requests are welcome!
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### License
Distributed under the **MIT License**. See `LICENSE` for more information.

---

## 👨‍💻 Author & Acknowledgements

**Devesh Upadhyay**  
*Data Scientist / Machine Learning Engineer*

- **GitHub:** [@techiiedev](https://github.com/techiiedev)
- **LinkedIn:** [linkedin.com/in/techiedev/](https://www.linkedin.com/in/techiedev/)
- **Email:** [iideveshupadhyay@gmail.com](mailto:iideveshupadhyay@gmail.com)

### Acknowledgements
- Thanks to the open-source **scikit-learn** and **Streamlit** communities.
- If you found this project helpful, please consider giving it a ⭐ on GitHub!

<div align="center">
  <sub>Built with ❤️ using Python, scikit-learn & Streamlit</sub>
</div>