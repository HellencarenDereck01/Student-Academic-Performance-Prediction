
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import pandas as pd
import os
import joblib
import sys

from src.logger import logger
from src.exception import CustomException


class DataTransformation:

    def get_data_transformer_object(self):

        try:
            numerical_columns = [
                'Attendance_Percentage',
                'Internal_Marks',
                'Assignment_Score',
                'Previous_Semester_Score',
                'Study_Hours_Per_Day'
            ]

            categorical_columns = ['Engagement_Level']

            numerical_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])

            categorical_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore'))
            ])

            preprocessor = ColumnTransformer(transformers=[
                ('num', numerical_pipeline, numerical_columns),
                ('cat', categorical_pipeline, categorical_columns)
            ])

            logger.info("Data transformer created successfully.")

            return preprocessor

        except Exception as error:
            logger.error("Error creating data transformer.")
            raise CustomException(error, sys)

    def initiate_data_transformation(self, train_data, test_data):

        try:
            logger.info("Starting data transformation.")

            # Separate features and target
            target_column = 'Final_Academic_Score'

            X_train = train_data.drop(columns=[target_column])
            y_train = train_data[target_column]

            X_test = test_data.drop(columns=[target_column])
            y_test = test_data[target_column]

            # Create preprocessor
            preprocessor = self.get_data_transformer_object()

            # Fit on training data and transform
            X_train_transformed = preprocessor.fit_transform(X_train)

            # Transform testing data
            X_test_transformed = preprocessor.transform(X_test)

            logger.info("Training and testing data transformed successfully.")

            # Save preprocessor
            os.makedirs('artifacts', exist_ok=True)

            joblib.dump(
                preprocessor,
                'artifacts/preprocessor.pkl'
            )

            logger.info("Preprocessor saved successfully.")
            logger.info("Data transformation completed.")

            return (
                X_train_transformed,
                X_test_transformed,
                y_train,
                y_test
            )

        except Exception as error:
            logger.error("Error occurred during data transformation.")
            raise CustomException(error, sys)
