
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys

from src.logger import logger
from src.exception import CustomException


class DataIngestion:

    def initiate_data_ingestion(self):

        try:
            logger.info("Starting data ingestion.")

            # Load the dataset
            data = pd.read_csv(
                "data/raw/student_performance_challenge33.csv"
            )

            logger.info("Dataset loaded successfully.")

            # Remove exact duplicate rows
            data = data.drop_duplicates()

            # Remove repeated Student IDs, keeping the first record
            data = data.drop_duplicates(
                subset="Student_ID",
                keep="first"
            )

            logger.info("Dataset cleaned successfully.")
            logger.info(f"Dataset shape: {data.shape}")

            # Separate input features and target
            X = data[
                [
                    "Attendance_Percentage",
                    "Internal_Marks",
                    "Assignment_Score",
                    "Previous_Semester_Score",
                    "Study_Hours_Per_Day",
                    "Engagement_Level"
                ]
            ]

            y = data["Final_Academic_Score"]

            # Split the dataset
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            # Combine features and target
            train_data = X_train.copy()
            train_data["Final_Academic_Score"] = y_train

            test_data = X_test.copy()
            test_data["Final_Academic_Score"] = y_test

            # Create artifacts folder
            os.makedirs("artifacts", exist_ok=True)

            # Save training and testing data
            train_data.to_csv(
                "artifacts/train.csv",
                index=False
            )

            test_data.to_csv(
                "artifacts/test.csv",
                index=False
            )

            logger.info("Training and testing datasets saved successfully.")
            logger.info("Data ingestion completed successfully.")

            return train_data, test_data

        except Exception as error:
            logger.error("Error occurred during data ingestion.")
            raise CustomException(error, sys)
