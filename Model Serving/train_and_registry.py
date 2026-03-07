import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pandas as pd
import numpy as np


mlflow.set_tracking_uri("http://localhost:5000")

data=pd.read_csv("dataset/winequality-red.csv",sep=";")
X=data.drop("quality",axis=1)
y=data["quality"]


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

params={"n_estimators":100,"max_depth":5,"random_state":42}

model=RandomForestRegressor(**params)
model.fit(X_train,y_train)

y_pred=model.predict(X_test)
rmse=np.sqrt(mean_squared_error(y_test,y_pred))


# start Mlflow run
with mlflow.start_run() as run:
    # Log parameters and metrics
    mlflow.log_params(params)
    mlflow.log_metric("rmse",rmse)

    #Infer model signature
    signature=infer_signature(X_test,y_pred)

    # Log and register the model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="wine_quality-model-one",
        signature=signature,
        registered_model_name="WineQuality-RandomForest-Model"
    )
