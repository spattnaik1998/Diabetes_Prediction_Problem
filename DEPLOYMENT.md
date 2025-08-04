# 🚀 Deployment Guide - Diabetes Prediction API

Complete step-by-step instructions to deploy and run the Diabetes Prediction API in Docker locally.

## 📋 Prerequisites

Before starting, ensure you have the following installed:

- **Docker**: Version 20.10+ 
- **Docker Compose**: Version 2.0+
- **Make**: For convenience commands (optional)
- **curl**: For testing API endpoints

### Verify Prerequisites

```bash
# Check Docker installation
docker --version
docker-compose --version

# Check if Docker daemon is running
docker ps

# Check Make (optional)
make --version
```

## 🏗️ Step 1: Project Setup

### 1.1 Create Project Directory

```bash
# Create and navigate to project directory
mkdir diabetes-prediction-api
cd diabetes-prediction-api
```

### 1.2 Create File Structure

Create the following directory structure:

```
diabetes-prediction-api/
├── main.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── README.md
├── .gitignore
├── test_api.py
├── src/
│   ├── __init__.py
│   ├── data_processor.py
│   ├── model_trainer.py
│   └── model_evaluator.py
├── data/
├── models/
└── logs/
```

### 1.3 Copy Application Files

Copy all the provided files to their respective locations:

1. **main.py** - Main FastAPI application
2. **src/data_processor.py** - Data processing module
3. **src/model_trainer.py** - Model training module
4. **src/model_evaluator.py** - Model evaluation module
5. **src/__init__.py** - Package initialization
6. **requirements.txt** - Python dependencies
7. **Dockerfile** - Container definition
8. **docker-compose.yml** - Service orchestration
9. **Makefile** - Automation commands
10. **test_api.py** - API test suite
11. **README.md** - Documentation
12. **.gitignore** - Git ignore rules

## 🚀 Step 2: Quick Deployment (Automated)

### Option A: Using Make Commands (Recommended)

```bash
# Setup directories and download dataset
make setup-dirs setup-data

# Build and run the application
make run

# The API will be available at:
# - Web Interface: http://localhost:8000
# - API Docs: http://localhost:8000/docs
# - Health Check: http://localhost:8000/health
```

### Option B: Manual Docker Commands

```bash
# Create directories
mkdir -p data models logs src

# Download diabetes dataset
curl -o data/diabetes.csv https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

# Add headers to CSV
echo "Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome" > data/diabetes_with_headers.csv
cat data/diabetes.csv >> data/diabetes_with_headers.csv
mv data/diabetes_with_headers.csv data/diabetes.csv

# Build and run with Docker Compose
docker-compose up -d --build
```

## 🧪 Step 3: Verify Deployment

### 3.1 Check Container Status

```bash
# Using Make
make status

# Or manually
docker-compose ps
```

You should see output similar to:
```
Name                          Command               State           Ports         
--------------------------------------------------------------------------------
diabetes-prediction-api   uvicorn main:app --host 0 ...   Up      0.0.0.0:8000->8000/tcp
```

### 3.2 Health Check

```bash
# Quick health check
make test-health

# Or manually
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00.123456",
  "model_loaded": false,
  "last_training": null
}
```

### 3.3 Access Web Interface

Open your browser and navigate to:
- **Main Interface**: http://localhost:8000
- **Interactive API Docs**: http://localhost:8000/docs

## 🤖 Step 4: Train the Model

### 4.1 Trigger Model Training

```bash
# Using Make
make train-model

# Or manually
curl -X POST "http://localhost:8000/train" \
     -H "Content-Type: application/json" \
     -d '{"retrain": true, "model_type": "random_forest"}'
```

### 4.2 Monitor Training Progress

```bash
# Follow logs in real-time
make logs-follow

# Or manually
docker-compose logs -f diabetes-prediction-api
```

Training typically takes 2-5 minutes. You'll see logs like:
```
INFO:src.data_processor:Starting data preprocessing pipeline...
INFO:src.model_trainer:Starting model training pipeline...
INFO:src.model_trainer:Best model: Random Forest
INFO:main:Model training completed successfully!
```

### 4.3 Verify Model is Loaded

```bash
curl http://localhost:8000/health
```

Response should show `"model_loaded": true`:
```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:35:00.123456",
  "model_loaded": true,
  "last_training": "2024-01-15T10:33:00.123456"
}
```

## 🔮 Step 5: Test Predictions

### 5.1 Make Sample Predictions

```bash
# Low risk case
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "pregnancies": 1,
       "glucose": 85,
       "blood_pressure": 65,
       "skin_thickness": 20,
       "insulin": 80,
       "bmi": 22.5,
       "diabetes_pedigree_function": 0.2,
       "age": 25
     }'

# High risk case  
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "pregnancies": 5,
       "glucose": 180,
       "blood_pressure": 90,
       "skin_thickness": 35,
       "insulin": 200,
       "bmi": 35.0,
       "diabetes_pedigree_function": 1.5,
       "age": 55
     }'
```

### 5.2 Run Comprehensive Tests

```bash
# Run full test suite
make test

# Or manually
python test_api.py
```

Expected output:
```
🏥 Diabetes Prediction API Test Suite
==================================================
 ✅ Health Check - PASSED
 ✅ Model Info - PASSED
 ✅ Model Features - PASSED
 ✅ Model Training - PASSED
 ✅ Predictions - PASSED
 ✅ Edge Cases - PASSED

Overall: 6/6 tests passed (100.0%)
🎉 All tests passed! The API is working correctly.
```

## 📊 Step 6: Explore the API

### 6.1 Interactive Documentation

Visit http://localhost:8000/docs to explore:
- All available endpoints
- Request/response schemas
- Try out predictions directly in the browser

### 6.2 Get Model Information

```bash
# Model metadata
curl http://localhost:8000/model/info

# Expected features
curl http://localhost:8000/model/features
```

### 6.3 Monitor Application

```bash
# View recent logs
make logs

# Follow logs in real-time
make logs-follow

# Access container shell for debugging
make shell
```

## 🔧 Step 7: Customization and Configuration

### 7.1 Environment Variables

Create a `.env` file for custom configuration:

```bash
# .env file
LOG_LEVEL=INFO
PYTHONPATH=/app
MODEL_TYPE=random_forest
```

### 7.2 Docker Compose Override

Create `docker-compose.override.yml` for local customization:

```yaml
version: '3.8'
services:
  diabetes-prediction-api:
    environment:
      - LOG_LEVEL=DEBUG
    ports:
      - "8001:8000"  # Use different port
```

### 7.3 Custom Dataset

Replace the dataset with your own:

```bash
# Replace with your diabetes dataset
cp your_diabetes_data.csv data/diabetes.csv

# Restart and retrain
make restart
make train-model
```

## 🚨 Troubleshooting

### Common Issues and Solutions

#### Issue 1: Port 8000 Already in Use

```bash
# Check what's using the port
lsof -i :8000

# Solution 1: Stop the conflicting service
sudo kill -9 <PID>

# Solution 2: Use a different port
docker-compose -p diabetes-api-custom up -d --scale diabetes-prediction-api=1
```

#### Issue 2: Container Won't Start

```bash
# Check container logs
docker-compose logs diabetes-prediction-api

# Check Docker daemon
systemctl status docker

# Restart Docker (if needed)
sudo systemctl restart docker
```

#### Issue 3: Model Training Fails

```bash
# Check if dataset exists
ls -la data/diabetes.csv

# Check container logs during training
docker-compose logs -f diabetes-prediction-api

# Re-download dataset
make setup-data
```

#### Issue 4: Permission Issues

```bash
# Fix file ownership
sudo chown -R $USER:$USER .

# Fix directory permissions
chmod -R 755 data models logs
```

### Debugging Commands

```bash
# Container status
docker-compose ps

# Resource usage
docker stats

# Access container shell
make shell

# Remove and rebuild
make clean
make build
make run
```

## 🔄 Step 8: CI/CD Integration

### 8.1 GitHub Actions Integration

Create `.github/workflows/ci.yml`:

```yaml
name: CI/CD Pipeline

on:
  push:
    branches: [ main, develop ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Docker
      uses: docker/setup-buildx-action@v2
    
    - name: Build application
      run: make ci-build
    
    - name: Run tests
      run: make ci-test
    
    - name: Upload test results
      uses: actions/upload-artifact@v3
      with:
        name: test-results
        path: test-results/

  deploy:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
    - uses: actions/checkout@v3
    
    - name: Deploy to production
      run: make ci-deploy
```

### 8.2 Local Development Workflow

```bash
# Development cycle
git checkout -b feature/new-feature
# Make changes...
make test                    # Run tests locally
git add . && git commit -m "Add new feature"
git push origin feature/new-feature
# Create pull request
```

## 📈 Step 9: Production Considerations

### 9.1 Production Docker Compose

Create `docker-compose.prod.yml`:

```yaml
version: '3.8'

services:
  diabetes-prediction-api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: diabetes-prediction-api-prod
    ports:
      - "80:8000"
    volumes:
      - ./data:/app/data:ro
      - models-data:/app/models
      - logs-data:/app/logs
    environment:
      - LOG_LEVEL=WARNING
      - PYTHONPATH=/app
    restart: always
    deploy:
      resources:
        limits:
          memory: 1G
          cpus: '0.5'
        reservations:
          memory: 512M
          cpus: '0.25'
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

  nginx:
    image: nginx:alpine
    container_name: diabetes-nginx
    ports:
      - "443:443"
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - diabetes-prediction-api
    restart: always

volumes:
  models-data:
  logs-data:
```

### 9.2 Security Hardening

```bash
# Create non-root user in Dockerfile
RUN adduser --system --group --no-create-home appuser
USER appuser

# Set proper file permissions
RUN chmod 755 /app && \
    chmod -R 644 /app/src && \
    chmod 755 /app/main.py
```

### 9.3 SSL/TLS Configuration

Create `nginx.conf`:

```nginx
events {
    worker_connections 1024;
}

http {
    upstream diabetes_api {
        server diabetes-prediction-api:8000;
    }

    server {
        listen 80;
        server_name your-domain.com;
        return 301 https://$server_name$request_uri;
    }

    server {
        listen 443 ssl;
        server_name your-domain.com;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;

        location / {
            proxy_pass http://diabetes_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
        }
    }
}
```

## 📊 Step 10: Monitoring and Maintenance

### 10.1 Application Monitoring

```bash
# Check application health
curl http://localhost:8000/health | jq

# Monitor resource usage
docker stats diabetes-prediction-api

# View application metrics
curl http://localhost:8000/model/info | jq
```

### 10.2 Log Management

```bash
# View logs by severity
docker-compose logs diabetes-prediction-api | grep ERROR
docker-compose logs diabetes-prediction-api | grep WARNING

# Rotate logs (production)
docker-compose logs --since="24h" diabetes-prediction-api > logs/app-$(date +%Y%m%d).log
```

### 10.3 Backup and Recovery

```bash
# Backup trained models
make backup-models

# Backup data
tar -czf backups/data-backup-$(date +%Y%m%d).tar.gz data/

# Restore from backup
tar -xzf backups/models-backup-20240115.tar.gz
make restart
```

### 10.4 Performance Optimization

```bash
# Monitor API response times
curl -w "@curl-format.txt" -o /dev/null -s "http://localhost:8000/health"

# Load testing with Apache Bench
ab -n 1000 -c 10 http://localhost:8000/health

# Memory profiling
docker exec diabetes-prediction-api pip install memory-profiler
docker exec diabetes-prediction-api python -m memory_profiler main.py
```

## 🎯 Step 11: Advanced Features

### 11.1 Model Versioning

```python
# Add to main.py
import datetime

def save_model_version():
    version = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    joblib.dump(model, f"models/model_v{version}.joblib")
    return version
```

### 11.2 A/B Testing Setup

```python
# Add A/B testing endpoint
@app.post("/predict/ab-test")
async def predict_ab_test(patient_data: PatientData):
    # Route 50% to model A, 50% to model B
    model_choice = "A" if hash(str(patient_data)) % 2 == 0 else "B"
    # Implementation...
```

### 11.3 Batch Predictions

```python
# Add batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(patients: List[PatientData]):
    predictions = []
    for patient in patients:
        # Process each patient...
        predictions.append(prediction)
    return predictions
```

## 🔍 Step 12: Validation and Quality Assurance

### 12.1 Data Quality Checks

```bash
# Validate dataset integrity
python -c "
import pandas as pd
df = pd.read_csv('data/diabetes.csv')
print(f'Dataset shape: {df.shape}')
print(f'Missing values: {df.isnull().sum().sum()}')
print(f'Outcome distribution: {df.Outcome.value_counts().to_dict()}')
"
```

### 12.2 Model Performance Validation

```bash
# Check model accuracy after deployment
curl -X POST "http://localhost:8000/model/validate" \
     -H "Content-Type: application/json"
```

### 12.3 Integration Testing

```bash
# End-to-end testing
python -c "
import requests
import json

# Test complete workflow
health = requests.get('http://localhost:8000/health')
print(f'Health: {health.json()}')

train = requests.post('http://localhost:8000/train', 
                     json={'retrain': True})
print(f'Training: {train.json()}')

predict = requests.post('http://localhost:8000/predict',
                       json={
                         'pregnancies': 2, 'glucose': 120,
                         'blood_pressure': 70, 'skin_thickness': 20,
                         'insulin': 80, 'bmi': 25.5,
                         'diabetes_pedigree_function': 0.5, 'age': 30
                       })
print(f'Prediction: {predict.json()}')
"
```

## 🎉 Congratulations!

You have successfully deployed a production-ready Diabetes Prediction API with:

✅ **Complete ML Pipeline**: Data processing, model training, evaluation  
✅ **REST API**: FastAPI with interactive documentation  
✅ **Containerization**: Docker with health checks and logging  
✅ **Testing**: Comprehensive test suite with validation  
✅ **CI/CD Ready**: Automation scripts and deployment workflows  
✅ **Production Features**: Security, monitoring, backup strategies  

### Next Steps

1. **Customize for your needs**: Modify the model, add features, adjust thresholds
2. **Deploy to cloud**: AWS, GCP, Azure deployment
3. **Add monitoring**: Prometheus, Grafana, ELK stack
4. **Scale horizontally**: Kubernetes, load balancing
5. **Implement MLOps**: Model versioning, automated retraining, drift detection

### Support and Resources

- **GitHub Issues**: Report bugs and request features
- **Documentation**: http://localhost:8000/docs
- **Logs**: `make logs-follow` for real-time debugging
- **Community**: Join our discussions and contribute

**Happy Predicting! 🏥🤖**