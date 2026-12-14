
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import numpy as np
import sys

from src.logger import logger
from src.exception import CustomException


class ModelTrainer:

    def train_model(self, X_train, y_train):

        try:
            logger.info("Starting XGBoost model training.")

            # Create the XGBoost model
            model = XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            )

            # Train the model
            model.fit(X_train, y_train)

            logger.info("XGBoost model trained successfully.")

            return model

        except Exception as error:
            logger.error("Error occurred during model training.")
            raise CustomException(error, sys)

    def evaluate_model(self, model, X_test, y_test):

        try:
            logger.info("Starting model evaluation.")

            # Make predictions
            predictions = model.predict(X_test)

            # Calculate evaluation metrics
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)

            logger.info(f"MAE: {mae}")
            logger.info(f"RMSE: {rmse}")
            logger.info(f"R2 Score: {r2}")

            print("Model Evaluation Results")
            print("MAE:", mae)
            print("RMSE:", rmse)
            print("R2 Score:", r2)

            return mae, rmse, r2

        except Exception as error:
            logger.error("Error occurred during model evaluation.")
            raise CustomException(error, sys)

    def save_model(self, model):

        try:
            logger.info("Saving trained model.")

            # Create artifacts folder
            os.makedirs("artifacts", exist_ok=True)

            # Save the trained model
            joblib.dump(model, "artifacts/model.pkl")

            logger.info("Model saved successfully.")

            print("Model saved successfully!")

        except Exception as error:
            logger.error("Error occurred while saving the model.")
            raise CustomException(error, sys)
