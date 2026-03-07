from mlflow.tracking import MlflowClient

client = MlflowClient(tracking_uri="http://localhost:5000")
# statging s getting deprecated.
client.transition_model_version_stage(
    name="WineQuality-RandomForest-Model",
    version=1,
    stage="Staging"
)