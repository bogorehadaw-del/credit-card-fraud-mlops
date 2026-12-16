import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn

from xgboost import XGBClassifier

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV
)

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)


def train():

    # Create output folders
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv("data/creditcard.csv")

    print("Original shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

    # Remove duplicates and missing target values
    df = df.drop_duplicates()
    df = df.dropna(subset=["Class"])

    print("Cleaned shape:", df.shape)

    # Separate features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Split into training and temporary sets
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Split temporary set into validation and testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\nDataset splitting:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    # Standardize Time and Amount
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), ["Time", "Amount"])
        ],
        remainder="passthrough"
    )

    # Calculate class weight
    normal = (y_train == 0).sum()
    fraud = (y_train == 1).sum()

    weight = normal / fraud

    print("\nClass weight:", weight)

    # Initialize XGBoost
    model = XGBClassifier(
        scale_pos_weight=weight,
        eval_metric="logloss",
        random_state=42,
        tree_method="hist",
        n_jobs=2
    )

    # Create preprocessing and training pipeline
    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
            .set_output(transform="pandas")
        ),
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Hyperparameter tuning
    parameters = {
        "model__n_estimators": [100, 150, 200],
        "model__max_depth": [3, 5, 7],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__subsample": [0.8, 1.0]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameters,
        n_iter=5,
        scoring="average_precision",
        cv=3,
        random_state=42,
        n_jobs=1,
        verbose=2
    )

    # Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Credit Card Fraud Detection")

    with mlflow.start_run():

        # Train model
        print("\nTraining XGBoost model...")
        search.fit(X_train, y_train)

        best_model = search.best_estimator_

        print("\nBest hyperparameters:")
        print(search.best_params_)

        # Validation
        val_predictions = best_model.predict(X_val)

        print("\nValidation results:")
        print(classification_report(
            y_val,
            val_predictions,
            zero_division=0
        ))

        # Test predictions
        predictions = best_model.predict(X_test)

        probabilities = best_model.predict_proba(
            X_test
        )[:, 1]

        # Calculate evaluation metrics
        metrics = {
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_test, probabilities
            ),
            "average_precision": average_precision_score(
                y_test, probabilities
            )
        }

        print("\nTest classification report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        print("\nFinal evaluation metrics:")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        # Save metrics
        with open("reports/metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        # Generate confusion matrix
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            cmap="Blues"
        )

        plt.title("XGBoost Confusion Matrix")
        plt.tight_layout()
        plt.savefig(
            "reports/confusion_matrix.png",
            dpi=150
        )
        plt.close()

        # Generate ROC curve
        RocCurveDisplay.from_predictions(
            y_test,
            probabilities
        )

        plt.title("XGBoost ROC Curve")
        plt.tight_layout()
        plt.savefig(
            "reports/roc_curve.png",
            dpi=150
        )
        plt.close()

        # Save trained model
        joblib.dump(
            best_model,
            "models/fraud_model.joblib"
        )

        # Record MLflow experiment
        mlflow.log_params(search.best_params_)
        mlflow.log_param("scale_pos_weight", weight)
        mlflow.log_metrics(metrics)

        mlflow.log_artifact("reports/metrics.json")
        mlflow.log_artifact("reports/confusion_matrix.png")
        mlflow.log_artifact("reports/roc_curve.png")

        mlflow.sklearn.log_model(
            best_model,
            "fraud_model"
        )

        print("\nTraining completed successfully!")
        print("Model saved in models/fraud_model.joblib")
        print("Evaluation results saved in reports.")

    return metrics


if __name__ == "__main__":
    train()
