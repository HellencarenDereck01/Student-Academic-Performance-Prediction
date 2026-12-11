
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import numpy as np


class ModelTrainer:

    def train_model(self, X_train, y_train):

        # Create the XGBoost model
        model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )

        # Train the model
        model.fit(X_train, y_train)

        print("XGBoost model trained successfully!")

        return model

    def evaluate_model(self, model, X_test, y_test):

        # Make predictions
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        print("Model Evaluation Results")
        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2 Score:", r2)

        return mae, rmse, r2

    def save_model(self, model):

        # Create artifacts folder
        os.makedirs("artifacts", exist_ok=True)

        # Save the trained model
        joblib.dump(model, "artifacts/model.pkl")

        print("Model saved successfully!")
