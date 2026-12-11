
import pandas as pd
from sklearn.model_selection import train_test_split
import os


class DataIngestion:

    def initiate_data_ingestion(self):

        # Load the dataset
        data = pd.read_csv(
            "data/raw/student_performance_challenge33.csv"
        )

        print("Dataset loaded successfully!")

        # Remove exact duplicate rows
        data = data.drop_duplicates()

        # Remove repeated Student IDs, keeping the first record
        data = data.drop_duplicates(
            subset="Student_ID",
            keep="first"
        )

        print("Dataset cleaned successfully!")
        print("Dataset shape:", data.shape)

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

        print("Training and testing datasets saved!")

        return train_data, test_data
