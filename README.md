# 🛒 Global Superstore: Sales Analysis & Machine Learning

An end-to-end data science project on the **Global Superstore** dataset (51,000+ orders), completed as part of the **Primeor Solutions AI & ML Internship**.
It covers data cleaning, exploratory analysis, a Power BI dashboard, classification, regression, customer segmentation, and business recommendations.

---

## 🔑 Key Findings

- **Discounts above 20% almost always lose money.** Orders with no discount were never at a loss; at 21–40% discount, 76% of orders lost money; above 40%, 98% did.
- **Discount is the strongest driver of loss**, confirmed by both feature importance and permutation importance.
- **Tables** is the only sub-category that loses money overall (about -64K), while **Copiers** is the most profitable (about +258K).
- **VIP customers are 14% of customers but bring 31.8% of total profit.** "Discount Seekers" are 17% of customers but bring only 2.5% of profit.

---

## 📊 Results at a Glance

| Task | Best Model | Result |
|---|---|---|
| **Classification**: will an order make a profit or a loss? | Gradient Boosting (balanced, tuned) | Accuracy **0.90**, Loss Recall **0.88** |
| **Regression**: how much profit will an order make? | Extra Trees (tuned) | R² **0.713** on test, **0.743** on unseen data |
| **Clustering**: which customer groups exist? | K-Means (k = 5) | 5 clear, actionable customer segments |

**Method used for both supervised tasks:** try 7 models with default settings using 5-fold cross-validation, tune the top models with GridSearch, then evaluate only the winner on the held-out test set.

### Classification model comparison
![Classification comparison](figures/classification_comparison.png)

### Regression model comparison
![Regression comparison](figures/regression_comparison.png)

### What drives the predictions?

| Loss prediction (Gradient Boosting) | Profit prediction (Extra Trees) |
|---|---|
| ![GB permutation importance](figures/gb_permutation_importance.png) | ![ET feature importance](figures/et_feature_importance.png) |
| **Discount** dominates: shuffling it drops F1 by about 0.37 | **Sales** (0.41), **discount** (0.23), and **shipping cost** (0.10) matter most |

---

## 👥 Customer Segments (K-Means, k = 5)

| Segment | Customers | Share of Profit | Recommendation |
|---|---|---|---|
| VIP | 14% | 31.8% | Protect and reward (loyalty program, priority service) |
| Profitable Lapsing | 28% | 30.2% | Win back with re-engagement campaigns |
| Big Buyers (High Discount) | 22.5% | 20.4% | Reduce discounts to grow margin |
| Active Now | 18.5% | 15.2% | Upsell and cross-sell while engaged |
| Discount Seekers | 17% | 2.5% | Cap discounts at 20% |

---

## 📁 Project Structure

| File | Description |
|---|---|
| `L1_T1_Preprocessing.ipynb` | Data cleaning: types, dates, missing values, duplicates, outliers |
| `L1_T2_EDA_Report.pdf` | Exploratory analysis (Power BI dashboard export) |
| `L1_T3_Feature_Engineering.ipynb` | New features, encoding, target creation |
| `L2_Classification.ipynb` | Profit / loss prediction (7 models + tuning) |
| `L2_Regression.ipynb` | Profit amount prediction (7 models + tuning) |
| `L3_T1_Clustering.ipynb` | Customer segmentation with K-Means |
| `L3_T2_Model_Comparison.ipynb` | Model comparison charts |
| `L3_T3_Predictions.ipynb` | Final models tested on unseen orders |
| `Final_Report.pdf` | Full written report with all results and recommendations |
| `Superstore_Dashboard.pbix` | Power BI dashboard |
| `Dataset.csv` | Original raw Global Superstore data |
| `cleaned_data.csv` / `features_data.csv` | Cleaned and model-ready data |
| `customer_segments.csv` | Each customer with their K-Means segment |
| `models/` | Saved models (`.pkl`), comparison tables, predictions |
| `figures/` | All charts used in the report |

---

## 🛠️ Tools

Python (pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib) · Jupyter / VS Code · Power BI

## ▶️ How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```
Then open the notebooks in order (L1 → L2 → L3) and run all cells. Keep the folder layout as it is, since the notebooks use relative paths.

---

## ⚠️ Limitations

- The dataset has no customer ID, so customers were grouped by name (some names may belong to more than one person).
- Shipping cost is known only after the order, so using it as an input slightly favors the models (data leakage risk), as noted in the report.

---

## 👤 Author

**Mohammad Shehab**: [mhmd.nsem04@gmail.com](mailto:mhmd.nsem04@gmail.com)
