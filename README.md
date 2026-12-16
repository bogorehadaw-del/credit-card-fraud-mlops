Credit Card Fraud Detection – MLOps Project

1. Project Overview

The goal of this project is to detect fraudulent credit card transactions using XGBoost and MLOps tools.

2. Dataset

The dataset was downloaded from Kaggle.

Total transactions: 284,807

Normal transactions: 284,315

Fraudulent transactions: 492

Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

3. Tools Used

Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Seaborn, MLflow and Git.

Planned tools: FastAPI, Docker, Docker Compose and GitHub Actions.

4. Data Preprocessing

I removed duplicates, handled missing values and standardized selected features. I used class weighting to handle imbalanced data.

The dataset was split into 70% training, 15% validation and 15% testing.

5. Model Development

I used XGBoost to detect fraud and RandomizedSearchCV to find suitable model parameters.

6. Model Results

Metric

Result

Precision

85.07%

Recall

80.28%

F1-Score

82.61%

ROC-AUC

97.22%

Average Precision

78.38%

7. Installation and Usage

Create a virtual environment:

python -m venv venv

Activate the environment:

venv\Scripts\activate

Install libraries:

pip install -r requirements.txt

Place creditcard.csv inside the data folder.

Run data analysis:

python src/eda.py

Train the model:

python src/train.py

8. Experiment Tracking

I used MLflow to save model results, parameters and artifacts.

Model name: CreditCardFraudModel

Version: 1

Start MLflow:

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

Open http://localhost:5000.

9. Challenges

I faced a class imbalance problem and solved it using class weighting. I also fixed an MLflow compatibility issue by installing SQLAlchemy 2.0.36.

10. Conclusion

This project helped me understand data preprocessing, model training, evaluation and experiment tracking.