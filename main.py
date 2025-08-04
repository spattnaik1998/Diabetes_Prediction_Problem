from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import logging
from typing import Dict, List, Optional
import os
from datetime import datetime
import json

# Import our custom modules
from src.data_processor import DataProcessor
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Diabetes Prediction API",
    description="A production-ready diabetes prediction system with data processing and model training capabilities",
    version="1.0.0"
)

# Pydantic models for request/response
class PatientData(BaseModel):
    pregnancies: int = Field(..., ge=0, le=20, description="Number of pregnancies")
    glucose: float = Field(..., gt=0, le=300, description="Glucose level")
    blood_pressure: float = Field(..., gt=0, le=200, description="Blood pressure")
    skin_thickness: float = Field(..., gt=0, le=100, description="Skin thickness")
    insulin: float = Field(..., gt=0, le=1000, description="Insulin level")
    bmi: float = Field(..., gt=0, le=70, description="Body Mass Index")
    diabetes_pedigree_function: float = Field(..., gt=0, le=5, description="Diabetes pedigree function")
    age: int = Field(..., ge=1, le=120, description="Age in years")

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    timestamp: str

class TrainingRequest(BaseModel):
    retrain: bool = True
    model_type: Optional[str] = "random_forest"

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    model_loaded: bool
    last_training: Optional[str] = None

# Global variables
model = None
scaler = None
model_metadata = {}

def load_model():
    """Load the trained model and scaler"""
    global model, scaler, model_metadata
    try:
        model_path = "models/best_model.joblib"
        scaler_path = "models/scaler.joblib"
        metadata_path = "models/model_metadata.json"
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            model = joblib.load(model_path)
            scaler = joblib.load(scaler_path)
            
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    model_metadata = json.load(f)
            
            logger.info("Model and scaler loaded successfully")
            return True
        else:
            logger.warning("Model files not found. Training required.")
            return False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

def determine_risk_level(probability: float) -> str:
    """Determine risk level based on prediction probability"""
    if probability < 0.3:
        return "Low Risk"
    elif probability < 0.7:
        return "Moderate Risk"
    else:
        return "High Risk"

@app.on_event("startup")
async def startup_event():
    """Initialize the application"""
    logger.info("Starting Diabetes Prediction API...")
    
    # Create necessary directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Try to load existing model
    if not load_model():
        logger.info("No pre-trained model found. Model training will be required.")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with basic HTML interface"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Diabetes Prediction API</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 800px; margin: 0 auto; }
            .endpoint { background: #f5f5f5; padding: 10px; margin: 10px 0; border-radius: 5px; }
            .method { color: #007bff; font-weight: bold; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🏥 Diabetes Prediction API</h1>
            <p>A production-ready diabetes prediction system with data processing and model training capabilities.</p>
            
            <h2>Available Endpoints:</h2>
            <div class="endpoint">
                <span class="method">GET</span> <strong>/health</strong> - Check API health status
            </div>
            <div class="endpoint">
                <span class="method">POST</span> <strong>/predict</strong> - Make diabetes prediction
            </div>
            <div class="endpoint">
                <span class="method">POST</span> <strong>/train</strong> - Train/retrain the model
            </div>
            <div class="endpoint">
                <span class="method">GET</span> <strong>/model/info</strong> - Get model information
            </div>
            <div class="endpoint">
                <span class="method">GET</span> <strong>/docs</strong> - Interactive API documentation
            </div>
            
            <h2>Example Usage:</h2>
            <pre>
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "pregnancies": 2,
       "glucose": 120,
       "blood_pressure": 70,
       "skin_thickness": 20,
       "insulin": 80,
       "bmi": 25.5,
       "diabetes_pedigree_function": 0.5,
       "age": 30
     }'
            </pre>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    model_loaded = model is not None and scaler is not None
    last_training = model_metadata.get('training_timestamp', None)
    
    return HealthResponse(
        status="healthy" if model_loaded else "model_not_loaded",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_loaded,
        last_training=last_training
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_diabetes(patient_data: PatientData):
    """Make diabetes prediction for a patient"""
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503, 
            detail="Model not loaded. Please train the model first using /train endpoint."
        )
    
    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([patient_data.dict()])
        
        # Rename columns to match training data format
        column_mapping = {
            'pregnancies': 'Pregnancies',
            'glucose': 'Glucose',
            'blood_pressure': 'BloodPressure',
            'skin_thickness': 'SkinThickness',
            'insulin': 'Insulin',
            'bmi': 'BMI',
            'diabetes_pedigree_function': 'DiabetesPedigreeFunction',
            'age': 'Age'
        }
        input_data = input_data.rename(columns=column_mapping)
        
        # Scale the features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]
        
        # Determine risk level
        risk_level = determine_risk_level(probability)
        
        logger.info(f"Prediction made: {prediction}, Probability: {probability:.3f}")
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/train")
async def train_model(background_tasks: BackgroundTasks, request: TrainingRequest = TrainingRequest()):
    """Train or retrain the diabetes prediction model"""
    
    def training_task():
        global model, scaler, model_metadata
        try:
            logger.info("Starting model training...")
            
            # Check if diabetes.csv exists
            data_path = "data/diabetes.csv"
            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Training data not found at {data_path}")
            
            # Initialize components
            data_processor = DataProcessor()
            model_trainer = ModelTrainer()
            model_evaluator = ModelEvaluator()
            
            # Load and process data
            logger.info("Loading and processing data...")
            df = pd.read_csv(data_path)
            df_processed = data_processor.preprocess_data(df)
            
            # Train model
            logger.info("Training model...")
            trained_model, trained_scaler, results = model_trainer.train_models(df_processed)
            
            # Evaluate model
            logger.info("Evaluating model...")
            evaluation_results = model_evaluator.evaluate_model(
                trained_model, df_processed, trained_scaler
            )
            
            # Save model artifacts
            logger.info("Saving model artifacts...")
            joblib.dump(trained_model, "models/best_model.joblib")
            joblib.dump(trained_scaler, "models/scaler.joblib")
            
            # Save metadata
            metadata = {
                'training_timestamp': datetime.now().isoformat(),
                'model_type': str(type(trained_model).__name__),
                'accuracy': float(evaluation_results.get('accuracy', 0)),
                'roc_auc': float(evaluation_results.get('roc_auc', 0)),
                'data_shape': df_processed.shape,
                'features': list(df_processed.columns[:-1])  # Exclude target column
            }
            
            with open("models/model_metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Update global variables
            model = trained_model
            scaler = trained_scaler
            model_metadata = metadata
            
            logger.info("Model training completed successfully!")
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            raise e
    
    try:
        # Run training in background
        background_tasks.add_task(training_task)
        
        return {
            "message": "Model training started in background",
            "status": "training_initiated",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to start training: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Training initiation failed: {str(e)}")

@app.get("/model/info")
async def get_model_info():
    """Get information about the current model"""
    if model is None:
        return {
            "status": "no_model",
            "message": "No model is currently loaded"
        }
    
    return {
        "status": "model_loaded",
        "metadata": model_metadata,
        "model_type": str(type(model).__name__),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/model/features")
async def get_model_features():
    """Get the features expected by the model"""
    expected_features = [
        {"name": "pregnancies", "type": "integer", "range": "0-20", "description": "Number of pregnancies"},
        {"name": "glucose", "type": "float", "range": "0-300", "description": "Glucose level"},
        {"name": "blood_pressure", "type": "float", "range": "0-200", "description": "Blood pressure"},
        {"name": "skin_thickness", "type": "float", "range": "0-100", "description": "Skin thickness"},
        {"name": "insulin", "type": "float", "range": "0-1000", "description": "Insulin level"},
        {"name": "bmi", "type": "float", "range": "0-70", "description": "Body Mass Index"},
        {"name": "diabetes_pedigree_function", "type": "float", "range": "0-5", "description": "Diabetes pedigree function"},
        {"name": "age", "type": "integer", "range": "1-120", "description": "Age in years"}
    ]
    
    return {
        "features": expected_features,
        "total_features": len(expected_features)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)