# Student Academic Performance Prediction

## Project Overview

**Student Academic Performance Prediction** is a machine learning project that uses academic and study-related factors to estimate students' final academic scores.

The project follows an end-to-end machine learning workflow, including data cleaning, exploratory data analysis (EDA), feature engineering, model development, evaluation, and deployment through a Flask web application.

The application, **Academic Insight**, provides a simple interface where users can enter student information and receive an estimated final academic score.

## Project Objectives

- Analyse factors associated with student academic performance.
- Clean and prepare student performance data for modelling.
- Perform exploratory data analysis to identify patterns and relationships.
- Select relevant academic and study-related features.
- Develop and compare regression models.
- Evaluate and optimise model performance using appropriate regression metrics.
- Build and deploy a web application for student academic score prediction.

## Dataset Description

The project uses a student performance dataset containing 5,010 initial records and 10 columns.

After data cleaning, including the removal of duplicate records and repeated student identifiers, the dataset contains **5,000 records**.

### Features Used

The following six features are used as model inputs:

| Feature | Description |
|---|---|
| Attendance_Percentage | Student's attendance percentage |
| Internal_Marks | Marks obtained in internal assessments |
| Assignment_Score | Student's assignment performance |
| Previous_Semester_Score | Score from the previous semester |
| Study_Hours_Per_Day | Average daily study hours |
| Engagement_Level | Student's level of academic engagement |

**Target variable:** `Final_Academic_Score`

The following columns are excluded from model training:

- `Student_ID`: Identifier rather than a predictive feature.
- `Performance_Band`: Derived from the final academic score.
- `Performance_Change`: Excluded to avoid target leakage.

## Exploratory Data Analysis and Preprocessing

Exploratory data analysis was performed to understand the dataset, examine feature distributions, and investigate relationships between student characteristics and final academic scores.

The preprocessing workflow includes:

- Removal of duplicate records and repeated student identifiers.
- Handling missing numerical values using median imputation.
- Handling missing categorical values using most-frequent imputation.
- Standardisation of numerical features using `StandardScaler`.
- Encoding categorical features using `OneHotEncoder`.
- Splitting the dataset into training and testing sets using an 80:20 ratio.

The train-test split uses `random_state=42` to support reproducibility.

## Model Development

Three regression algorithms were developed and evaluated:

1. **Linear Regression** – Used as a baseline regression model.
2. **Random Forest Regressor** – Used to capture nonlinear relationships in the data.
3. **XGBoost Regressor** – Used as a gradient-boosting approach for predictive modelling.

The models were evaluated using:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted scores.
- **Root Mean Squared Error (RMSE):** Measures prediction error while giving greater weight to larger errors.
- **R-squared (R²):** Measures the proportion of variation in the target variable explained by the model.

### Model Evaluation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4.3198 | 5.3122 | 0.6829 |
| Random Forest | 4.7015 | 5.8259 | 0.6186 |
| XGBoost | 4.4780 | 5.5311 | 0.6563 |

The models were compared using the same test split. Linear Regression achieved the lowest MAE and RMSE and the highest R² among the three initial models.

XGBoost was subsequently selected for the application, with the aim of using a model capable of learning nonlinear relationships.

### Selected Model Configuration

The XGBoost model uses the following configuration:

| Parameter | Value |
|---|---:|
| n_estimators | 200 |
| learning_rate | 0.05 |
| max_depth | 3 |
| random_state | 42 |

The selected model and preprocessing object are saved as reusable artifacts for prediction.

## Web Application – Academic Insight

The project includes a Flask-based web application called **Academic Insight**.

The application allows users to:

- Access the project homepage.
- View information about the project.
- Enter student academic and study-related information.
- Generate an estimated final academic score.
- View the prediction result and corresponding performance category.

The prediction workflow follows these steps:

1. The user enters student information through the web form.
2. Flask collects and validates the submitted information.
3. The input is converted into a Pandas DataFrame.
4. The saved preprocessing object transforms the input.
5. The trained XGBoost model generates a prediction.
6. The application displays the estimated academic score.

The prediction pipeline loads the saved model and preprocessor once when the application starts and reuses them for subsequent predictions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and machine learning |
| XGBoost | Gradient-boosting regression |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory data analysis |
| Flask | Web application development |
| Joblib | Saving and loading model artifacts |
| Git and GitHub | Version control and source code management |
| Gunicorn | WSGI application server |
| Render | Web application deployment |

## Project Structure

```text
Student-Academic-Performance-Prediction/
│
├── data/
│   └── raw/
│       └── student_performance_challenge33.csv
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── train_pipeline.py
│   │   └── predict_pipeline.py
│   │
│   ├── logger.py
│   └── exception.py
│
├── artifacts/
│   ├── model.pkl
│   └── preprocessor.pkl
│
├── logs/
│
├── templates/
│   ├── home.html
│   ├── index.html
│   ├── about.html
│   └── results.html
│
├── static/
│   └── images/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/HellencarenDereck01/Student-Academic-Performance-Prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd Student-Academic-Performance-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Prepare the Dataset

Place the dataset in:

```text
data/raw/student_performance_challenge33.csv
```

### 7. Train the Model

Run the training pipeline:

```bash
python -m src.pipeline.train_pipeline
```

This generates the trained model and preprocessing artifacts in the `artifacts/` directory.

### 8. Run the Flask Application

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

## Deployment

The Academic Insight application is deployed using **Render**.

- **Source code:** GitHub
- **Hosting platform:** Render
- **Application framework:** Flask
- **Production server:** Gunicorn
- **Deployment branch:** main

### Live Application

[Academic Insight – Student Academic Performance Prediction](https://academic-insight.onrender.com)

The application is hosted on Render's free tier. As a result, the service may become inactive after a period without requests. The first request after inactivity may take longer while the service starts up.

## Logging and Exception Handling

The project includes a logging and custom exception-handling system to improve error tracking and debugging.

- Application events and operations are recorded in timestamped log files.
- Errors are captured with relevant file and line-number information.
- Custom exceptions provide more detailed error reporting throughout the training and prediction pipelines.

## Limitations

- The model's predictions depend on the quality and representativeness of the available dataset.
- Prediction accuracy may vary for students with academic characteristics that are not well represented in the training data.
- The selected model's performance should be validated further using additional data.
- Predicted scores are estimates and should not be treated as guaranteed academic outcomes.

## Future Improvements

- Evaluate the model using additional and more diverse student datasets.
- Explore further feature engineering and hyperparameter optimisation.
- Investigate model interpretability to better understand the contribution of individual features.
- Improve prediction reliability through additional validation.
- Extend the application with student performance analytics and visual reporting.

## Conclusion

This project demonstrates the application of data science and machine learning techniques to student academic performance prediction.

By combining data preprocessing, exploratory analysis, regression modelling, model evaluation, and Flask-based deployment, the project provides an end-to-end solution for generating estimated student academic scores through the Academic Insight web application.

---

**Developed as a Data Science and Data Engineering academic project.**
