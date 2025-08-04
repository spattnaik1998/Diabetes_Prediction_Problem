import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import logging

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation"""
    
    def __init__(self):
        pass
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate comprehensive evaluation metrics"""
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='binary')
        metrics['recall'] = recall_score(y_true, y_pred, average='binary')
        metrics['f1_score'] = f1_score(y_true, y_pred, average='binary')
        
        # ROC-AUC (if probabilities available)
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Sensitivity and Specificity
        tn, fp, fn, tp = cm.ravel()
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
        metrics['positive_predictive_value'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['negative_predictive_value'] = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        return metrics
    
    def cross_validation_evaluation(self, model, X, y, cv_folds=5):
        """Perform cross-validation evaluation"""
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        
        # Different scoring metrics
        scoring_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        cv_results = {}
        
        for metric in scoring_metrics:
            scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
            cv_results[f'cv_{metric}_mean'] = scores.mean()
            cv_results[f'cv_{metric}_std'] = scores.std()
            
            logger.info(f"CV {metric.capitalize()}: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return cv_results
    
    def feature_importance_analysis(self, model, feature_names):
        """Analyze feature importance if available"""
        importance_data = {}
        
        if hasattr(model, 'feature_importances_'):
            # Tree-based models
            importance_values = model.feature_importances_
            importance_data['type'] = 'feature_importances'
            
        elif hasattr(model, 'coef_'):
            # Linear models
            importance_values = np.abs(model.coef_[0])
            importance_data['type'] = 'coefficients'
            
        else:
            logger.info("Model doesn't support feature importance analysis")
            return None
        
        # Create feature importance dataframe
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_values
        }).sort_values('importance', ascending=False)
        
        importance_data['importance_df'] = feature_importance
        importance_data['top_features'] = feature_importance.head(5).to_dict('records')
        
        logger.info("Top 5 Important Features:")
        for idx, row in feature_importance.head().iterrows():
            logger.info(f"  {row['feature']}: {row['importance']:.4f}")
        
        return importance_data
    
    def evaluate_model(self, model, df_processed, scaler, test_size=0.2):
        """Comprehensive model evaluation"""
        logger.info("Starting comprehensive model evaluation...")
        
        from sklearn.model_selection import train_test_split
        
        # Prepare data
        feature_columns = [col for col in df_processed.columns if col != 'Outcome']
        X = df_processed[feature_columns].copy()
        y = df_processed['Outcome'].copy()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = pd.DataFrame(
            scaler.transform(X_train), 
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test), 
            columns=X_test.columns,
            index=X_test.index
        )
        
        # Ensure model is trained
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        y_pred_proba_train = None
        y_pred_proba_test = None
        
        if hasattr(model, 'predict_proba'):
            y_pred_proba_train = model.predict_proba(X_train_scaled)[:, 1]
            y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics for training set
        logger.info("Training Set Evaluation:")
        train_metrics = self.calculate_metrics(y_train, y_pred_train, y_pred_proba_train)
        
        # Calculate metrics for test set
        logger.info("Test Set Evaluation:")
        test_metrics = self.calculate_metrics(y_test, y_pred_test, y_pred_proba_test)
        
        # Cross-validation
        cv_metrics = self.cross_validation_evaluation(model, X_train_scaled, y_train)
        
        # Feature importance
        feature_importance = self.feature_importance_analysis(model, feature_columns)
        
        # Model performance summary
        logger.info("="*50)
        logger.info("MODEL EVALUATION SUMMARY")
        logger.info("="*50)
        logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        logger.info(f"Test Precision: {test_metrics['precision']:.4f}")
        logger.info(f"Test Recall: {test_metrics['recall']:.4f}")
        logger.info(f"Test F1-Score: {test_metrics['f1_score']:.4f}")
        if 'roc_auc' in test_metrics:
            logger.info(f"Test ROC-AUC: {test_metrics['roc_auc']:.4f}")
        logger.info(f"Test Sensitivity: {test_metrics['sensitivity']:.4f}")
        logger.info(f"Test Specificity: {test_metrics['specificity']:.4f}")
        
        # Check for overfitting
        train_accuracy = train_metrics['accuracy']
        test_accuracy = test_metrics['accuracy']
        accuracy_diff = train_accuracy - test_accuracy
        
        if accuracy_diff > 0.05:
            logger.warning(f"Potential overfitting detected! Training accuracy ({train_accuracy:.4f}) "
                          f"is {accuracy_diff:.4f} higher than test accuracy ({test_accuracy:.4f})")
        else:
            logger.info(f"Good generalization: Training-Test accuracy difference is {accuracy_diff:.4f}")
        
        # Compile comprehensive results
        evaluation_results = {
            'model_name': str(type(model).__name__),
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'cv_metrics': cv_metrics,
            'feature_importance': feature_importance,
            'overfitting_check': {
                'train_accuracy': train_accuracy,
                'test_accuracy': test_accuracy,
                'accuracy_difference': accuracy_diff,
                'potentially_overfitting': accuracy_diff > 0.05
            },
            'data_info': {
                'total_samples': len(df_processed),
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'feature_count': len(feature_columns),
                'class_distribution': y.value_counts().to_dict()
            }
        }
        
        # Additional insights
        logger.info("\nKey Insights:")
        if test_metrics['recall'] < 0.7:
            logger.info("- Low recall: Model might miss many diabetes cases")
        if test_metrics['precision'] < 0.7:
            logger.info("- Low precision: Model might have many false positives")
        if 'roc_auc' in test_metrics and test_metrics['roc_auc'] > 0.8:
            logger.info("- Good discriminative ability (ROC-AUC > 0.8)")
        
        logger.info("Model evaluation completed successfully!")
        
        return evaluation_results
    
    def generate_evaluation_report(self, evaluation_results):
        """Generate a formatted evaluation report"""
        model_name = evaluation_results['model_name']
        test_metrics = evaluation_results['test_metrics']
        cv_metrics = evaluation_results['cv_metrics']
        
        report = f"""
DIABETES PREDICTION MODEL EVALUATION REPORT
==========================================

Model: {model_name}
Evaluation Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

PERFORMANCE METRICS
------------------
Test Set Performance:
  • Accuracy: {test_metrics['accuracy']:.4f}
  • Precision: {test_metrics['precision']:.4f}
  • Recall (Sensitivity): {test_metrics['recall']:.4f}
  • F1-Score: {test_metrics['f1_score']:.4f}
  • Specificity: {test_metrics['specificity']:.4f}
"""
        
        if 'roc_auc' in test_metrics:
            report += f"  • ROC-AUC: {test_metrics['roc_auc']:.4f}\n"
        
        report += f"""
Cross-Validation Results:
  • CV Accuracy: {cv_metrics['cv_accuracy_mean']:.4f} (+/- {cv_metrics['cv_accuracy_std'] * 2:.4f})
  • CV Precision: {cv_metrics['cv_precision_mean']:.4f} (+/- {cv_metrics['cv_precision_std'] * 2:.4f})
  • CV Recall: {cv_metrics['cv_recall_mean']:.4f} (+/- {cv_metrics['cv_recall_std'] * 2:.4f})
  • CV F1-Score: {cv_metrics['cv_f1_mean']:.4f} (+/- {cv_metrics['cv_f1_std'] * 2:.4f})
"""
        
        if 'cv_roc_auc_mean' in cv_metrics:
            report += f"  • CV ROC-AUC: {cv_metrics['cv_roc_auc_mean']:.4f} (+/- {cv_metrics['cv_roc_auc_std'] * 2:.4f})\n"
        
        # Overfitting check
        overfitting = evaluation_results['overfitting_check']
        report += f"""
OVERFITTING ANALYSIS
-------------------
Training Accuracy: {overfitting['train_accuracy']:.4f}
Test Accuracy: {overfitting['test_accuracy']:.4f}
Difference: {overfitting['accuracy_difference']:.4f}
Status: {'⚠️  Potentially Overfitting' if overfitting['potentially_overfitting'] else '✅ Good Generalization'}

"""
        
        # Feature importance
        if evaluation_results['feature_importance']:
            report += "TOP IMPORTANT FEATURES\n"
            report += "----------------------\n"
            for i, feature in enumerate(evaluation_results['feature_importance']['top_features'], 1):
                report += f"{i}. {feature['feature']}: {feature['importance']:.4f}\n"
        
        return report