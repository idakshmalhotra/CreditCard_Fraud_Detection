# Credit Card Fraud Detection using Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white) ![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-blue)

A machine learning project that identifies potentially fraudulent credit card transactions using a Random Forest classifier. It explores highly imbalanced financial transaction data and evaluates fraud detection performance beyond conventional accuracy metrics.

## Business Problem

Financial institutions must identify fraudulent transactions while minimizing disruption to legitimate customers. Since fraudulent transactions represent a tiny fraction of overall activity, accuracy alone can be misleading. This project evaluates the trade-off between detecting fraud and avoiding false alarms using precision, recall, F1-score and Matthews correlation coefficient (MCC).

## Dataset

The [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains anonymized credit card transactions.

| Attribute | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud prevalence | 0.173% |
| Input features | 30 |
| Target | Class (0 = legitimate, 1 = fraud) |

The features include `Time`, `Amount` and anonymized variables `V1`–`V28`.

**Dataset availability:** `creditcard.csv` is excluded from this repository because it exceeds GitHub's 100 MB file limit. Download it from Kaggle and place it in the project directory before running the notebook.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Transaction Dataset] --> B[Exploratory Data Analysis]
    B --> C[Class Imbalance and Amount Analysis]
    C --> D[Correlation Heatmap]
    D --> E[Feature and Target Separation]
    E --> F[80-20 Train-Test Split]
    F --> G[Random Forest Training]
    G --> H[Fraud Classification]
    H --> I[Performance Metrics and Confusion Matrix]
```

The notebook uses an 80:20 train-test split with `random_state=42` and a Random Forest classifier with default hyperparameters. The model learns from labeled transactions and predicts whether unseen transactions belong to the legitimate or fraudulent class.

## Model Performance

Results recorded in the uploaded notebook:

| Metric | Score |
|---|---:|
| Accuracy | 99.9579% |
| Precision | 96.25% |
| Recall | 78.57% |
| F1-score | 86.52% |
| Matthews correlation coefficient | 0.8694 |

### Interpretation

- **Precision:** 96.25% of transactions flagged as fraudulent were actually fraudulent.
- **Recall:** The model identified 78.57% of actual fraudulent transactions in the test set.
- **F1-score:** Balances precision and recall for the minority class.
- **MCC:** Measures classification quality while accounting for all four confusion matrix outcomes.

Although overall accuracy is high, an always-legitimate classifier would achieve approximately 99.83% accuracy on the full dataset. Recall and precision therefore provide more meaningful insight into fraud detection effectiveness. Approximately 21.43% of actual test-set fraud cases were missed by the recorded model.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and analysis |
| NumPy | Numerical data representation |
| Scikit-learn | Model training and evaluation |
| Matplotlib | Visualization |
| Seaborn | Correlation and confusion matrix heatmaps |
| Jupyter Notebook | Interactive experimentation |

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/idakshmalhotra/CreditCard_Fraud_Detection.git
cd CreditCard_Fraud_Detection
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn notebook
```

### 3. Download the dataset

Download and extract `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Place it alongside the notebook.

### 4. Run the notebook

```bash
jupyter notebook ML___Credit_Card_Fraud_Detection.ipynb
```

For local execution, ensure the dataset-loading cell uses a relative path instead of the original Google Colab path:

```python
data = pd.read_csv("creditcard.csv")
```

Run all cells in sequence to reproduce the analysis and train the classifier. Exact scores may vary because the Random Forest classifier does not currently specify a random seed.

## Project Structure

```text
CreditCard_Fraud_Detection/
├── ML___Credit_Card_Fraud_Detection.ipynb
├── README.md
├── .gitignore
└── creditcard.csv  # Download separately; not tracked by Git
```

## Limitations and Future Enhancements

- Evaluate class weighting and resampling techniques to improve minority-class recall.
- Compare Random Forest with Logistic Regression and gradient boosting models.
- Add precision-recall curves, threshold optimization and stratified cross-validation.
- Evaluate temporal generalization and the financial cost of missed fraud versus false alarms.
- Introduce explainability using SHAP and explore real-time inference through an API.

This project is an experimental offline classification pipeline, not a production-ready fraud prevention system.

## Author

**Daksh Malhotra**

- GitHub: [idakshmalhotra](https://github.com/idakshmalhotra)
- Portfolio: [dakshmalhotra.dev](https://dakshmalhotra.dev)

## Acknowledgements

Credit to the original dataset contributors and the Machine Learning Group at ULB for making the anonymized transaction dataset available through Kaggle.
