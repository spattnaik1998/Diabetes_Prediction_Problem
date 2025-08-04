# 🏥 Diabetes Prediction API

A production-ready diabetes prediction system built with FastAPI, featuring comprehensive data processing, machine learning model training, and Docker deployment for CI/CD workflows.

## 🌟 Features

- **🔮 Real-time Predictions**: REST API for diabetes risk assessment
- **🤖 Multiple ML Models**: Logistic Regression, Naive Bayes, SVM, Random Forest
- **📊 Data Processing Pipeline**: Automated data cleaning, missing value imputation, outlier detection
- **🏗️ Production Ready**: Docker containerization, health checks, logging
- **📈 Model Evaluation**: Comprehensive metrics, cross-validation, feature importance
- **🔄 CI/CD Ready**: Automated testing, deployment scripts, monitoring
- **📖 Interactive Documentation**: Swagger UI with detailed API docs

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- Make (optional, for convenience commands)
- Python 3.9+ (for local development)

### 1. Clone and Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd diabetes-prediction-api

# Create project structure and download data
make setup-dirs setup-data
```

### 2. Build and Run

```bash
# Build and start the application
make run

# Or manually with docker-compose
docker-compose up -d
```

### 3. Access the Application

- **Web Interface**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs  
- **Health Check**: http://localhost:8000/health

### 4. Train the Model

```bash
# Trigger model training
make train-model

# Or via API
curl -X POST "http://localhost:8000/train" \
     -H "Content-Type: application/json" \
     -d '{"retrain": true, "model_type": "random_forest"}'
```

### 5. Make Predictions

```bash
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
```

## 📋 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web interface |
| GET | `/health` | Health status |
| GET | `/docs` | Interactive API documentation |
| POST | `/predict` | Make diabetes prediction |
| POST | `/train` | Train/retrain model |
| GET | `/model/info` | Model metadata |
| GET | `/model/features` | Expected input features |

## 🏗️ Architecture

```
├── main.py                 # FastAPI application
├── src/
│   ├── data_processor.py   # Data cleaning & preprocessing  
│   ├── model_trainer.py    # ML model training
│   └── model_evaluator.py  # Model evaluation & metrics
├── data/
│   └── diabetes.csv        # Training dataset
├── models/                 # Trained model artifacts
├── logs/                   # Application logs
├── Dockerfile              # Container definition
├── docker-compose.yml      # Service orchestration
├── requirements.txt        # Python dependencies
├── Makefile               # Automation commands
└── test_api.py            # API test suite
```

## 🔄 CI/CD Pipeline

### Local Development

```bash
# Development mode with auto-reload
make run-dev

# Run tests
make test

# View logs
make logs-follow

# Access container shell
make shell
```

### Production Deployment

```bash
# Build for production
make ci-build

# Run production tests
make ci-test

# Deploy to production
make ci-deploy
```

### Testing

```bash
# Full test suite
make test

# Quick health check
make test-health

# Manual testing
python test_api.py
```

## 📊 Data Science Pipeline

### 1. Data Processing
- **Missing Value Handling**: KNN imputation for biologically implausible zeros
- **Outlier Detection**: IQR-based outlier identification
- **Feature Engineering**: BMI categories, age groups, glucose categories
- **Data Validation**: Comprehensive input validation

### 2. Model Training
- **Multiple Algorithms**: Logistic Regression, Naive Bayes, SVM, Random Forest
- **Hyperparameter Tuning**: Grid search with cross-validation
- **Model Selection**: Best model selection based on ROC-AUC
- **Feature Scaling**: StandardScaler for numerical features

### 3. Model Evaluation
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Cross-Validation**: 5-fold stratified cross-validation
- **Overfitting Detection**: Training vs. test performance comparison
- **Feature Importance**: Analysis of most predictive features

## 🔧 Configuration

### Environment Variables

```bash
# Optional environment variables
LOG_LEVEL=INFO
PYTHONPATH=/app
```

### Docker Volumes

- `./data:/app/data` - Training data persistence
- `./models:/app/models` - Model artifacts persistence  
- `./logs:/app/logs` - Log files persistence

## 📈 Monitoring & Logging

### Health Monitoring

```bash
# Check application health
curl http://localhost:8000/health

# View container status
make status

# Follow logs in real-time
make logs-follow
```

### Model Performance

The API provides detailed model information:

```bash
# Get model metadata
curl http://localhost:8000/model/info

# Get feature requirements
curl http://localhost:8000/model/features
```

## 🧪 Testing

### Automated Tests

The test suite includes:
- **Health checks**
- **Model training validation**
- **Prediction accuracy tests**
- **Edge case handling**
- **Input validation**

```bash
# Run all tests
make test

# Example test output:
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

### Manual Testing

```bash
# Test different risk levels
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

## 🚨 Troubleshooting

### Common Issues

1. **Port already in use**
   ```bash
   # Check what's using port 8000
   lsof -i :8000
   
   # Kill the process or use different port
   docker-compose -f docker-compose.yml up -d -p 8001:8000
   ```

2. **Model not loaded**
   ```bash
   # Check if diabetes.csv exists in data/
   ls -la data/
   
   # Trigger model training
   make train-model
   ```

3. **Container build issues**
   ```bash
   # Clean and rebuild
   make clean
   make build
   ```

### Logs and Debugging

```bash
# View detailed logs
make logs

# Access container for debugging
make shell

# Check container status
docker-compose ps
```

## 📦 Production Deployment

### Docker Production Setup

1. **Optimize for production**:
   ```dockerfile
   # Multi-stage build for smaller images
   FROM python:3.9-slim as builder
   # ... build dependencies
   
   FROM python:3.9-slim as runtime  
   # ... runtime only
   ```

2. **Security considerations**:
   - Non-root user execution
   - Resource limits
   - Health checks
   - Secrets management

3. **Scaling**:
   ```yaml
   # docker-compose.prod.yml
   services:
     diabetes-api:
       deploy:
         replicas: 3
         resources:
           limits:
             memory: 512M
           reservations:
             memory: 256M
   ```

### Kubernetes Deployment

```yaml
# k8s-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: diabetes-prediction-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: diabetes-api
  template:
    metadata:
      labels:
        app: diabetes-api
    spec:
      containers:
      - name: api
        image: diabetes-prediction-api:latest
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "256Mi"
            cpu: "250m"
          limits:
            memory: "512Mi"
            cpu: "500m"
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `make test`
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🎯 Next Steps

- [ ] Add model versioning and A/B testing
- [ ] Implement real-time model monitoring
- [ ] Add more sophisticated feature engineering
- [ ] Implement batch prediction endpoints
- [ ] Add Prometheus metrics collection
- [ ] Create Grafana dashboards
- [ ] Add model drift detection
- [ ] Implement automated retraining pipeline

---

**Made with ❤️ for healthcare AI applications**