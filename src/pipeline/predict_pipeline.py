
import pandas as pd
import joblib


class PredictPipeline:

    def predict(self, features):

        # Load the saved preprocessor
        preprocessor = joblib.load(
            "artifacts/preprocessor.pkl"
        )

        # Load the trained model
        model = joblib.load(
            "artifacts/model.pkl"
        )

        # Transform the input data
        data = preprocessor.transform(features)

        # Generate prediction
        predictions = model.predict(data)

        return predictions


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

        return pd.DataFrame(data)
