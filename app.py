
from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get student information from the form
        student = CustomData(
            Attendance_Percentage=float(request.form["attendance"]),
            Internal_Marks=float(request.form["internal_marks"]),
            Assignment_Score=float(request.form["assignment"]),
            Previous_Semester_Score=float(request.form["previous_score"]),
            Study_Hours_Per_Day=float(request.form["study_hours"]),
            Engagement_Level=request.form["engagement"]
        )

        # Convert information into a DataFrame
        student_data = student.get_data_as_dataframe()

        # Make prediction
        prediction = PredictPipeline().predict(student_data)

        result = round(prediction[0], 2)

        return render_template(
            "index.html",
            prediction=result
        )

    except ValueError:
        return render_template(
            "index.html",
            error="Please enter valid numerical values."
        )


if __name__ == "__main__":
    app.run(debug=True)
