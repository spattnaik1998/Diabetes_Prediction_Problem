import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import logging

logger = logging.getLogger(__name__)

class DataProcessor:
    """Handles data cleaning and preprocessing operations"""
    
    def __init__(self):
        self.zero_as_missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'BMI', 'Insulin']
        self.imputer = None
        
    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate input data format and columns"""
        required_columns = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        logger.info(f"Data validation passed. Shape: {df.shape}")
        return df[required_columns].copy()
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values and implausible zeros"""
        df_cleaned = df.copy()
        
        # Replace implausible zeros with NaN
        for col in self.zero_as_missing_cols:
            if col in df_cleaned.columns:
                zero_count = (df_cleaned[col] == 0).sum()
                if zero_count > 0:
                    logger.info(f"Replacing {zero_count} zeros in {col} with NaN")
                    df_cleaned[col] = df_cleaned[col].replace(0, np.nan)
        
        # Check missing values
        missing_summary = df_cleaned.isnull().sum()
        total_missing = missing_summary.sum()
        
        if total_missing > 0:
            logger.info(f"Found {total_missing} missing values across all columns")
            
            # Apply KNN imputation
            logger.info("Applying KNN imputation...")
            X = df_cleaned.drop('Outcome', axis=1)
            y = df_cleaned['Outcome']
            
            self.imputer = KNNImputer(n_neighbors=5)
            X_imputed = self.imputer.fit_transform(X)
            
            # Create imputed dataframe
            df_imputed = pd.DataFrame(X_imputed, columns=X.columns)
            df_imputed['Outcome'] = y.values
            
            # Verify no missing values remain
            remaining_missing = df_imputed.isnull().sum().sum()
            if remaining_missing == 0:
                logger.info("KNN imputation completed successfully")
            else:
                logger.warning(f"Still {remaining_missing} missing values after imputation")
            
            return df_imputed
        else:
            logger.info("No missing values found")
            return df_cleaned
    
    def detect_outliers(self, df: pd.DataFrame) -> dict:
        """Detect outliers using IQR method"""
        outlier_info = {}
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if 'Outcome' in numeric_cols:
            numeric_cols.remove('Outcome')
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            outlier_percentage = len(outliers) / len(df) * 100
            
            outlier_info[col] = {
                'count': len(outliers),
                'percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            
            logger.info(f"{col}: {len(outliers)} outliers ({outlier_percentage:.1f}%)")
        
        return outlier_info
    
    def create_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional features that might be useful"""
        df_enhanced = df.copy()
        
        # BMI categories
        df_enhanced['BMI_Category'] = pd.cut(
            df_enhanced['BMI'],
            bins=[0, 18.5, 25, 30, 100],
            labels=[0, 1, 2, 3],  # 0: Underweight, 1: Normal, 2: Overweight, 3: Obese
            include_lowest=True
        ).astype(float)
        
        # Age groups
        df_enhanced['Age_Group'] = pd.cut(
            df_enhanced['Age'],
            bins=[0, 30, 45, 60, 100],
            labels=[0, 1, 2, 3],  # 0: Young, 1: Middle, 2: Mature, 3: Senior
            include_lowest=True
        ).astype(float)
        
        # Glucose categories (based on medical thresholds)
        df_enhanced['Glucose_Category'] = pd.cut(
            df_enhanced['Glucose'],
            bins=[0, 100, 125, 300],
            labels=[0, 1, 2],  # 0: Normal, 1: Prediabetic, 2: Diabetic
            include_lowest=True
        ).astype(float)
        
        # Blood pressure categories
        df_enhanced['BP_Category'] = pd.cut(
            df_enhanced['BloodPressure'],
            bins=[0, 80, 90, 140, 200],
            labels=[0, 1, 2, 3],  # 0: Normal, 1: High Normal, 2: High, 3: Very High
            include_lowest=True
        ).astype(float)
        
        logger.info("Created derived features: BMI_Category, Age_Group, Glucose_Category, BP_Category")
        return df_enhanced
    
    def preprocess_data(self, df: pd.DataFrame, include_derived_features: bool = False) -> pd.DataFrame:
        """Complete preprocessing pipeline"""
        logger.info("Starting data preprocessing pipeline...")
        
        # Step 1: Validate data
        df_validated = self.validate_data(df)
        
        # Step 2: Handle missing values
        df_cleaned = self.handle_missing_values(df_validated)
        
        # Step 3: Detect outliers (for information only)
        outlier_info = self.detect_outliers(df_cleaned)
        
        # Step 4: Create derived features (optional)
        if include_derived_features:
            df_processed = self.create_derived_features(df_cleaned)
            logger.info("Included derived features in the processed dataset")
        else:
            df_processed = df_cleaned
            logger.info("Using original features only")
        
        # Step 5: Final validation
        final_missing = df_processed.isnull().sum().sum()
        if final_missing > 0:
            logger.error(f"Preprocessing failed: {final_missing} missing values remain")
            raise ValueError("Preprocessing failed due to remaining missing values")
        
        logger.info(f"Preprocessing completed successfully. Final shape: {df_processed.shape}")
        return df_processed
    
    def get_feature_columns(self, include_derived: bool = False) -> list:
        """Get the list of feature columns (excluding target)"""
        base_features = [
            'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
        ]
        
        if include_derived:
            derived_features = ['BMI_Category', 'Age_Group', 'Glucose_Category', 'BP_Category']
            return base_features + derived_features
        
        return base_features