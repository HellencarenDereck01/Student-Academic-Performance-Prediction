
from flask import Flask, render_template, request
from src.pipeline.predict_pipeline import CustomData, PredictPipeline

app = Flask(__name__)


# HOME PAGE
@app.route("/")
def home():
    return render_template("home.html")


# PREDICTION FORM PAGE
@app.route("/predict-form")
def prediction_form():
    return render_template(
        "index.html",
        form_data={},
        prediction=None,
        student_identifier=None,
        error=None
    )


# ABOUT PROJECT PAGE
@app.route("/about")
def about():
    return render_template("about.html")


# GENERATE PREDICTION
@app.route("/predict", methods=["POST"])
def predict():

    form_data = request.form.to_dict()

    student_identifier = form_data.get("student_identifier", "")

    try:
        student = CustomData(
            Attendance_Percentage=float(form_data["attendance"]),
            Internal_Marks=float(form_data["internal_marks"]),
            Assignment_Score=float(form_data["assignment"]),
            Previous_Semester_Score=float(form_data["previous_score"]),
            Study_Hours_Per_Day=float(form_data["study_hours"]),
            Engagement_Level=form_data["engagement"]
        )

        student_data = student.get_data_as_dataframe()

        prediction = PredictPipeline().predict(student_data)

        result = float(prediction[0])

        # Display the result on the new results page
        return render_template(
            "results.html",
            prediction=result,
            student_identifier=student_identifier
        )

    except ValueError:
        return render_template(
            "index.html",
            form_data=form_data,
            prediction=None,
            student_identifier=student_identifier,
            error="Please enter valid information."
        )


if __name__ == "__main__":
    app.run(debug=True)
