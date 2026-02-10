import pandas as pd
import pickle
import yaml
import os
import mlflow

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from mlflow.models import infer_signature
from urllib.parse import urlparse

# Load training params
with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)["train"]

# MLflow (DagsHub)
os.environ["MLFLOW_TRACKING_URI"] = "https://dagshub.com/poorviyadav04/machinelearningpipeline.mlflow"
os.environ["MLFLOW_TRACKING_USERNAME"] = "poorviyadav04"
os.environ["MLFLOW_TRACKING_PASSWORD"] = "0f983e91c1fc5a817abf1c904b97af0fc8717988"

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_experiment("machinelearningpipeline")

def train(data_path, model_path, random_state, n_estimators, max_depth):
    df = pd.read_csv(data_path)

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    with mlflow.start_run(run_name="train"):
        grid_search = GridSearchCV(
            estimator=RandomForestClassifier(random_state=random_state),
            param_grid=param_grid,
            cv=3,
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_

        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Log params
        for k, v in grid_search.best_params_.items():
            mlflow.log_param(k, v)

        mlflow.log_metric("accuracy", accuracy)

        # Log artifacts
        cm = confusion_matrix(y_test, y_pred)
        cr = classification_report(y_test, y_pred)

        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        signature = infer_signature(X_train, y_train)

        tracking_type = urlparse(mlflow.get_tracking_uri()).scheme
        if tracking_type != "file":
            mlflow.sklearn.log_model(
                best_model,
                "model",
                registered_model_name="BestModel",
                signature=signature
            )
        else:
            mlflow.sklearn.log_model(
                best_model,
                "model",
                signature=signature
            )

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

        print(f"Model saved to {model_path}")
        print(f"Training accuracy: {accuracy}")

if __name__ == "__main__":
    train(
        params["data"],
        params["model"],
        params["random_state"],
        params["n_estimators"],
        params["max_depth"]
    )

