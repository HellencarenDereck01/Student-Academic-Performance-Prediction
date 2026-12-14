
import pandas as pd
import joblib
import sys

from src.logger import logger
from src.exception import CustomException


class PredictPipeline:

    def predict(self, features):

        try:
            logger.info("Starting prediction process.")

            # Load the saved preprocessor
            preprocessor = joblib.load(
                "artifacts/preprocessor.pkl"
            )

            logger.info("Preprocessor loaded successfully.")

            # Load the trained model
            model = joblib.load(
                "artifacts/model.pkl"
            )

            logger.info("Trained model loaded successfully.")

            # Transform the input data
            data = preprocessor.transform(features)

            # Generate prediction
            predictions = model.predict(data)

            logger.info("Prediction generated successfully.")

            return predictions

        except Exception as error:
            logger.error("Error occurred during prediction.")
            raise CustomException(error, sys)


class CustomData:

    def __init__(
        self,
        Attendance_Percentage,
        Internal_Marks,
        Assignment_Score,
        Previous_Semester_Score,
        Study_Hours_Per_Day,
        Engagement_Level
    ):

        self.Attendance_Percentage = Attendance_Percentage
        self.Internal_Marks = Internal_Marks
        self.Assignment_Score = Assignment_Score
        self.Previous_Semester_Score = Previous_Semester_Score
        self.Study_Hours_Per_Day = Study_Hours_Per_Day
        self.Engagement_Level = Engagement_Level

    def get_data_as_dataframe(self):

        try:
            data = {
                "Attendance_Percentage": [
                    self.Attendance_Percentage
                ],
                "Internal_Marks": [
                    self.Internal_Marks
                ],
                "Assignment_Score": [
                    self.Assignment_Score
                ],
                "Previous_Semester_Score": [
                    self.Previous_Semester_Score
                ],
                "Study_Hours_Per_Day": [
                    self.Study_Hours_Per_Day
                ],
                "Engagement_Level": [
                    self.Engagement_Level
                ]
            }

            dataframe = pd.DataFrame(data)

            logger.info("Student input converted into DataFrame.")

            return dataframe

        except Exception as error:
            logger.error("Error converting student input into DataFrame.")
            raise CustomException(error, sys)
