import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(df, remove_date=True, handle_missing="Drop", 
                           scale_features=True, encode_categorical=True, test_size=0.2, random_state=42):
    """
    Complete data preprocessing pipeline
    """
    # Make a copy
    data = df.copy()
    
    # Remove date column if specified
    if remove_date and 'date' in data.columns:
        data = data.drop('date', axis=1)
    
    # Separate features and target
    if 'Load_Type' not in data.columns:
        raise ValueError("Load_Type column not found in data")
    
    X = data.drop('Load_Type', axis=1)
    y = data['Load_Type']
    
    # Store original feature names
    feature_names = X.columns.tolist()
    
    # Handle missing values
    if handle_missing != "Drop":
        # Numerical columns
        numerical_cols = X.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            if handle_missing == "Fill with mean":
                imputer = SimpleImputer(strategy='mean')
            else:  # Fill with median
                imputer = SimpleImputer(strategy='median')
            
            X[numerical_cols] = imputer.fit_transform(X[numerical_cols])
        
        # Categorical columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X[categorical_cols] = imputer_cat.fit_transform(X[categorical_cols])
    else:
        # Drop rows with missing values
        initial_shape = X.shape[0]
        X = X.dropna()
        y = y.loc[X.index]
        print(f"Dropped {initial_shape - X.shape[0]} rows with missing values")
    
    # Store preprocessors
    preprocessors = {}
    
    # Encode categorical variables
    if encode_categorical:
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            preprocessors[col] = le
    
    # Encode target variable
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    preprocessors['target_encoder'] = le_target
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    
    # Scale features
    if scale_features:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        preprocessors['scaler'] = scaler
        
        return X_train_scaled, X_test_scaled, y_train, y_test, preprocessors, feature_names
    
    return X_train.values, X_test.values, y_train, y_test, preprocessors, feature_names

def get_feature_info(X, feature_names):
    """
    Get basic information about features
    """
    feature_info = []
    
    for i, name in enumerate(feature_names):
        feature_data = X[:, i] if isinstance(X, np.ndarray) else X.iloc[:, i]
        
        info = {
            'Feature': name,
            'Mean': np.mean(feature_data),
            'Std': np.std(feature_data),
            'Min': np.min(feature_data),
            'Max': np.max(feature_data),
            'Missing': np.sum(np.isnan(feature_data)) if isinstance(feature_data, np.ndarray) else feature_data.isna().sum()
        }
        feature_info.append(info)
    
    return pd.DataFrame(feature_info)
