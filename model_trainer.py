import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ModelTrainer:
    """Handles model training and selection"""
    
    def __init__(self):
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Naive Bayes': GaussianNB(),
            'SVM': SVC(random_state=42, probability=True),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        
        self.hyperparameter_grids = {
            'Logistic Regression': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            },
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'SVM': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
        }
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2):
        """Prepare data for training"""
        logger.info("Preparing data for training...")
        
        # Separate features and target
        feature_columns = [col for col in df.columns if col != 'Outcome']
        X = df[feature_columns].copy()
        y = df['Outcome'].copy()
        
        logger.info(f"Features: {feature_columns}")
        logger.info(f"Dataset shape: {X.shape}, Target distribution: {y.value_counts().to_dict()}")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Convert back to DataFrames for easier handling
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)
        
        logger.info(f"Training set: {X_train_scaled.shape[0]} samples")
        logger.info(f"Test set: {X_test_scaled.shape[0]} samples")
        logger.info(f"Training diabetes rate: {y_train.mean():.3f}")
        logger.info(f"Test diabetes rate: {y_test.mean():.3f}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
    
    def train_baseline_models(self, X_train, y_train, X_test, y_test):
        """Train baseline models without hyperparameter tuning"""
        logger.info("Training baseline models...")
        
        results = {}
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'test_accuracy': accuracy,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
            
            logger.info(f"{name} - CV: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f}), "
                       f"Test Acc: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}")
        
        return results
    
    def tune_hyperparameters(self, X_train, y_train, model_name: str, base_model):
        """Perform hyperparameter tuning for a specific model"""
        if model_name not in self.hyperparameter_grids:
            logger.info(f"No hyperparameter grid defined for {model_name}, using default parameters")
            return base_model
        
        logger.info(f"Tuning hyperparameters for {model_name}...")
        
        grid_search = GridSearchCV(
            base_model,
            self.hyperparameter_grids[model_name],
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_
    
    def select_best_model(self, results: dict):
        """Select the best model based on ROC-AUC score"""
        best_model_name = max(results.keys(), key=lambda x: results[x]['roc_auc'])
        best_result = results[best_model_name]
        
        logger.info(f"Best model: {best_model_name}")
        logger.info(f"Best ROC-AUC score: {best_result['roc_auc']:.4f}")
        logger.info(f"Best test accuracy: {best_result['test_accuracy']:.4f}")
        
        return best_model_name, best_result['model'], best_result
    
    def train_models(self, df: pd.DataFrame, tune_hyperparameters: bool = True):
        """Complete model training pipeline"""
        logger.info("Starting model training pipeline...")
        
        try:
            # Prepare data
            X_train, X_test, y_train, y_test, scaler = self.prepare_data(df)
            
            # Train baseline models
            baseline_results = self.train_baseline_models(X_train, y_train, X_test, y_test)
            
            # Hyperparameter tuning (optional)
            if tune_hyperparameters:
                logger.info("Starting hyperparameter tuning...")
                tuned_models = {}
                
                for name, base_model in self.models.items():
                    # Create fresh instance for tuning
                    if name == 'Logistic Regression':
                        fresh_model = LogisticRegression(random_state=42, max_iter=1000)
                    elif name == 'Naive Bayes':
                        fresh_model = GaussianNB()
                    elif name == 'SVM':
                        fresh_model = SVC(random_state=42, probability=True)
                    elif name == 'Random Forest':
                        fresh_model = RandomForestClassifier(random_state=42)
                    
                    tuned_model = self.tune_hyperparameters(X_train, y_train, name, fresh_model)
                    tuned_models[name] = tuned_model
                
                # Evaluate tuned models
                logger.info("Evaluating tuned models...")
                tuned_results = {}
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                
                for name, model in tuned_models.items():
                    # Cross-validation
                    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
                    
                    # Train on full training set
                    model.fit(X_train, y_train)
                    
                    # Predictions
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    
                    # Metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    roc_auc = roc_auc_score(y_test, y_pred_proba)
                    
                    tuned_results[name] = {
                        'model': model,
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std(),
                        'test_accuracy': accuracy,
                        'roc_auc': roc_auc,
                        'y_pred': y_pred,
                        'y_pred_proba': y_pred_proba
                    }
                    
                    logger.info(f"Tuned {name} - CV: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f}), "
                               f"Test Acc: {accuracy:.4f}, ROC-AUC: {roc_auc:.4f}")
                
                # Use tuned results for final selection
                final_results = tuned_results
            else:
                final_results = baseline_results
            
            # Select best model
            best_model_name, best_model, best_result = self.select_best_model(final_results)
            
            # Generate final evaluation
            y_pred_final = best_result['y_pred']
            y_pred_proba_final = best_result['y_pred_proba']
            
            logger.info("Final Model Performance:")
            logger.info(f"Accuracy: {best_result['test_accuracy']:.4f}")
            logger.info(f"ROC-AUC: {best_result['roc_auc']:.4f}")
            logger.info("\nClassification Report:")
            logger.info(f"\n{classification_report(y_test, y_pred_final)}")
            
            # Feature importance (if available)
            if hasattr(best_model, 'feature_importances_'):
                feature_importance = pd.DataFrame({
                    'Feature': X_train.columns,
                    'Importance': best_model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                logger.info("Feature Importance (Top 5):")
                for idx, row in feature_importance.head().iterrows():
                    logger.info(f"{row['Feature']}: {row['Importance']:.4f}")
            
            training_summary = {
                'best_model_name': best_model_name,
                'best_model': best_model,
                'scaler': scaler,
                'test_accuracy': best_result['test_accuracy'],
                'roc_auc': best_result['roc_auc'],
                'cv_mean': best_result['cv_mean'],
                'cv_std': best_result['cv_std'],
                'all_results': final_results,
                'confusion_matrix': confusion_matrix(y_test, y_pred_final).tolist(),
                'feature_columns': list(X_train.columns)
            }
            
            logger.info("Model training pipeline completed successfully!")
            return best_model, scaler, training_summary
            
        except Exception as e:
            logger.error(f"Model training failed: {str(e)}")
            raise e