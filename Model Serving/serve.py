from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np


app=FastAPI(title="Random Forest wine quality",description="Wine pred",version="1.0.0")

mlflow.set_tracking_uri("http://localhost:5000")
# @alias in the end we can use @production @dev @ staging alias.....staging is getting deprecated in mlflow

model_uri="models:/WineQuality-RandomForest-Model@winner"

try:
    model = mlflow.sklearn.load_model(model_uri)
    print(f"Model loaded successfully")
    print(f"Model type: {type(model)}")
    if hasattr(model, 'feature_names_in_'):
        expected_features = list(model.feature_names_in_)
        print(f"Model expects these feature names: {expected_features}")
    else:
        print("No feature_names_in_ attribute")
except Exception as e:
    raise Exception(f"Failed to load model: {str(e)}")

# Define input data schema
class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

@app.get("/")
def read_root():
    return {"message": "Wine Quality Prediction API"}

@app.get("/test")
def test_prediction():
    """Test endpoint with hardcoded values"""
    try:
        # Test with exact column names the model expects
        test_data = pd.DataFrame([{
            "fixed acidity": 7.4,
            "volatile acidity": 0.7,
            "citric acid": 0.0,
            "residual sugar": 1.9,
            "chlorides": 0.076,
            "free sulfur dioxide": 11.0,
            "total sulfur dioxide": 34.0,
            "density": 0.9978,
            "pH": 3.51,
            "sulphates": 0.56,
            "alcohol": 9.4
        }])
        
        print(f"Test DataFrame columns: {list(test_data.columns)}")
        print(f"Test DataFrame:\n{test_data}")
        
        # Try prediction
        prediction = model.predict(test_data)
        return {"test_prediction": float(prediction[0]), "status": "success"}
        
    except Exception as e:
        print(f"Test prediction failed: {str(e)}")
        return {"error": str(e), "status": "failed"}

@app.post("/predict/")
def predict(wine: WineFeatures):
    try:
        # Method 1: Direct dictionary approach (what we've been trying)
        print("=== Method 1: Direct dictionary ===")
        data1 = pd.DataFrame([{
            "fixed acidity": wine.fixed_acidity,
            "volatile acidity": wine.volatile_acidity,
            "citric acid": wine.citric_acid,
            "residual sugar": wine.residual_sugar,
            "chlorides": wine.chlorides,
            "free sulfur dioxide": wine.free_sulfur_dioxide,
            "total sulfur dioxide": wine.total_sulfur_dioxide,
            "density": wine.density,
            "pH": wine.pH,
            "sulphates": wine.sulphates,
            "alcohol": wine.alcohol
        }])
        print(f"Method 1 columns: {list(data1.columns)}")
        
        # Method 2: Using numpy array with explicit columns
        print("=== Method 2: Numpy array with columns ===")
        values = np.array([[
            wine.fixed_acidity, wine.volatile_acidity, wine.citric_acid,
            wine.residual_sugar, wine.chlorides, wine.free_sulfur_dioxide,
            wine.total_sulfur_dioxide, wine.density, wine.pH,
            wine.sulphates, wine.alcohol
        ]])
        
        columns = [
            "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
            "chlorides", "free sulfur dioxide", "total sulfur dioxide", 
            "density", "pH", "sulphates", "alcohol"
        ]
        
        data2 = pd.DataFrame(values, columns=columns)
        print(f"Method 2 columns: {list(data2.columns)}")
        
        # Method 3: Try without feature name validation (if possible)
        print("=== Method 3: Check sklearn version and model properties ===")
        import sklearn
        print(f"Sklearn version: {sklearn.__version__}")
        
        # Try to disable feature name validation if sklearn version supports it
        try:
            if hasattr(model, 'set_params'):
                print("Model has set_params method")
            prediction = model.predict(data1)
            return {"prediction": float(prediction[0]), "method": "success with method 1"}
        except Exception as e1:
            print(f"Method 1 failed: {e1}")
            try:
                prediction = model.predict(data2)
                return {"prediction": float(prediction[0]), "method": "success with method 2"}
            except Exception as e2:
                print(f"Method 2 failed: {e2}")
                raise Exception(f"All methods failed. Method 1: {e1}, Method 2: {e2}")
        
    except Exception as e:
        print(f"Final error: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
