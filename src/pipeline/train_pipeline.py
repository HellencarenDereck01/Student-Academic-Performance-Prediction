
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer


def main():

    # Step 1: Load and split the dataset
    ingestion = DataIngestion()
    train_data, test_data = ingestion.initiate_data_ingestion()

    # Step 2: Transform the data
    transformation = DataTransformation()

    X_train, X_test, y_train, y_test = (
        transformation.initiate_data_transformation(
            train_data, test_data
        )
    )

    # Step 3: Train the model
    trainer = ModelTrainer()
    model = trainer.train_model(X_train, y_train)

    # Step 4: Evaluate the model
    trainer.evaluate_model(model, X_test, y_test)

    # Step 5: Save the model
    trainer.save_model(model)


if __name__ == "__main__":
    main()
