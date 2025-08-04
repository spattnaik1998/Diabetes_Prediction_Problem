# Diabetes Prediction API - Makefile
# Production-ready CI/CD commands

.PHONY: help build run stop clean test logs shell setup-data

# Default target
help:
	@echo "🏥 Diabetes Prediction API - Available Commands"
	@echo "=============================================="
	@echo "Setup Commands:"
	@echo "  setup-data     - Download and prepare the diabetes dataset"
	@echo "  setup-dirs     - Create necessary directories"
	@echo ""
	@echo "Development Commands:"
	@echo "  build          - Build the Docker image"
	@echo "  run            - Run the application with Docker Compose"
	@echo "  run-dev        - Run in development mode with live reload"
	@echo "  stop           - Stop all containers"
	@echo "  restart        - Restart the application"
	@echo ""
	@echo "Testing Commands:"
	@echo "  test           - Run API tests"
	@echo "  test-health    - Quick health check"
	@echo "  train-model    - Trigger model training"
	@echo ""
	@echo "Monitoring Commands:"
	@echo "  logs           - View application logs" 
	@echo "  logs-follow    - Follow application logs in real-time"
	@echo "  shell          - Access container shell"
	@echo "  status         - Show container status"
	@echo ""
	@echo "Maintenance Commands:"
	@echo "  clean          - Clean up containers and images"
	@echo "  clean-all      - Clean everything including volumes"
	@echo "  backup-models  - Backup trained models"
	@echo ""

# Setup commands
setup-dirs:
	@echo "📁 Creating necessary directories..."
	@mkdir -p data models logs src
	@echo "✅ Directories created successfully"

setup-data:
	@echo "📊 Setting up diabetes dataset..."
	@mkdir -p data
	@if [ ! -f data/diabetes.csv ]; then \
		echo "⬇️  Downloading diabetes dataset..."; \
		curl -o data/diabetes.csv https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv; \
		echo "Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age,Outcome" > data/diabetes_with_headers.csv; \
		cat data/diabetes.csv >> data/diabetes_with_headers.csv; \
		mv data/diabetes_with_headers.csv data/diabetes.csv; \
		echo "✅ Dataset downloaded and prepared"; \
	else \
		echo "✅ Dataset already exists"; \
	fi

# Build and run commands
build: setup-dirs
	@echo "🔨 Building Docker image..."
	@docker-compose build
	@echo "✅ Build completed successfully"

run: setup-dirs setup-data
	@echo "🚀 Starting Diabetes Prediction API..."
	@docker-compose up -d
	@echo "✅ Application is running at http://localhost:8000"
	@echo "📖 API Documentation: http://localhost:8000/docs"
	@echo "🔍 Health Check: http://localhost:8000/health"

run-dev: setup-dirs setup-data
	@echo "🔧 Starting in development mode..."
	@docker-compose -f docker-compose.yml -f docker-compose.dev.yml up --build

stop:
	@echo "🛑 Stopping application..."
	@docker-compose down
	@echo "✅ Application stopped"

restart: stop run

# Testing commands
test:
	@echo "🧪 Running API tests..."
	@python test_api.py

test-health:
	@echo "🏥 Quick health check..."
	@curl -f http://localhost:8000/health || echo "❌ API is not responding"

train-model:
	@echo "🤖 Triggering model training..."
	@curl -X POST "http://localhost:8000/train" \
		-H "Content-Type: application/json" \
		-d '{"retrain": true, "model_type": "random_forest"}'

# Monitoring commands
logs:
	@echo "📋 Showing application logs..."
	@docker-compose logs diabetes-prediction-api

logs-follow:
	@echo "📋 Following application logs (Ctrl+C to stop)..."
	@docker-compose logs -f diabetes-prediction-api

shell:
	@echo "🐚 Accessing container shell..."
	@docker-compose exec diabetes-prediction-api /bin/bash

status:
	@echo "📊 Container status:"
	@docker-compose ps

# Maintenance commands
clean:
	@echo "🧹 Cleaning up containers and images..."
	@docker-compose down --rmi local
	@docker system prune -f
	@echo "✅ Cleanup completed"

clean-all:
	@echo "🧹 Cleaning everything including volumes..."
	@docker-compose down -v --rmi all
	@docker system prune -a -f --volumes
	@echo "✅ Deep cleanup completed"

backup-models:
	@echo "💾 Backing up trained models..."
	@mkdir -p backups
	@tar -czf backups/models-backup-$(shell date +%Y%m%d-%H%M%S).tar.gz models/
	@echo "✅ Models backed up to backups/ directory"

# CI/CD Pipeline Commands
ci-build:
	@echo "🔄 CI/CD: Building application..."
	@docker build -t diabetes-prediction-api:latest .

ci-test: ci-build
	@echo "🔄 CI/CD: Running tests..."
	@docker run --rm -d --name diabetes-test -p 8001:8000 diabetes-prediction-api:latest
	@sleep 10
	@curl -f http://localhost:8001/health || (docker stop diabetes-test && exit 1)
	@docker stop diabetes-test
	@echo "✅ CI/CD tests passed"

ci-deploy:
	@echo "🔄 CI/CD: Deploying application..."
	@docker-compose -f docker-compose.prod.yml up -d
	@echo "✅ Production deployment completed"

# Development helpers
format:
	@echo "🎨 Formatting code..."
	@black src/ main.py test_api.py
	@echo "✅ Code formatted"

lint:
	@echo "🔍 Linting code..."
	@flake8 src/ main.py test_api.py
	@echo "✅ Linting completed"

# Quick demo
demo: run
	@echo "🎭 Running demo..."
	@sleep 15
	@echo "Training model..."
	@curl -X POST "http://localhost:8000/train" -H "Content-Type: application/json" -d '{"retrain": true}'
	@sleep 30
	@echo "Making sample prediction..."
	@curl -X POST "http://localhost:8000/predict" \
		-H "Content-Type: application/json" \
		-d '{"pregnancies": 2, "glucose": 120, "blood_pressure": 70, "skin_thickness": 20, "insulin": 80, "bmi": 25.5, "diabetes_pedigree_function": 0.5, "age": 30}'
	@echo "\n🎉 Demo completed! Visit http://localhost:8000 for the web interface"