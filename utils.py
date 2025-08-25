import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

def save_models(models, filename=None):
    """
    Save trained models to disk
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"steel_models_{timestamp}.pkl"
    
    os.makedirs("models", exist_ok=True)
    filepath = os.path.join("models", filename)
    
    joblib.dump(models, filepath)
    return filepath

def load_models(filepath):
    """
    Load trained models from disk
    """
    return joblib.load(filepath)

def create_sample_data():
    """
    Create sample data for demonstration
    """
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'date': pd.date_range('2018-01-01', periods=n_samples, freq='15T'),
        'Usage_kWh': np.random.normal(27.4, 33.4, n_samples),
        'Lagging_Current_Reactive.Power_kVarh': np.random.normal(13.0, 16.3, n_samples),
        'Leading_Current_Reactive_Power_kVarh': np.random.exponential(3.9, n_samples),
        'CO2(tCO2)': np.random.exponential(0.01, n_samples),
        'Lagging_Current_Power_Factor': np.random.normal(80.6, 18.9, n_samples),
        'Leading_Current_Power_Factor': np.random.normal(84.4, 30.5, n_samples),
        'NSM': np.random.normal(42750, 24941, n_samples),
        'WeekStatus': np.random.choice(['Weekday', 'Weekend'], n_samples, p=[0.72, 0.28]),
        'Day_of_week': np.random.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 
                                       'Friday', 'Saturday', 'Sunday'], n_samples),
        'Load_Type': np.random.choice(['Light_Load', 'Medium_Load', 'Maximum_Load'], 
                                    n_samples, p=[0.52, 0.28, 0.20])
    }
    
    # Ensure positive values for certain columns
    data['Usage_kWh'] = np.abs(data['Usage_kWh'])
    data['Lagging_Current_Reactive.Power_kVarh'] = np.abs(data['Lagging_Current_Reactive.Power_kVarh'])
    data['Leading_Current_Reactive_Power_kVarh'] = np.abs(data['Leading_Current_Reactive_Power_kVarh'])
    data['CO2(tCO2)'] = np.abs(data['CO2(tCO2)'])
    data['Lagging_Current_Power_Factor'] = np.clip(data['Lagging_Current_Power_Factor'], 0, 100)
    data['Leading_Current_Power_Factor'] = np.clip(data['Leading_Current_Power_Factor'], 0, 100)
    data['NSM'] = np.abs(data['NSM'])
    
    return pd.DataFrame(data)

def export_results(results, filename=None):
    """
    Export results to CSV
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_results_{timestamp}.csv"
    
    # Create results dataframe
    results_data = []
    for model_name, result in results.items():
        results_data.append({
            'Model': model_name,
            'Train_Accuracy': result['train_accuracy'],
            'Test_Accuracy': result['test_accuracy'],
            'Precision': result['test_precision'],
            'Recall': result['test_recall'],
            'F1_Score': result['test_f1'],
            'CV_Mean': result['cv_mean'],
            'CV_Std': result['cv_std'],
            'Training_Time': result['training_time']
        })
    
    df = pd.DataFrame(results_data)
    df.to_csv(filename, index=False)
    return filename

def validate_data(df):
    """
    Validate input data format
    """
    required_columns = [
        'Usage_kWh', 'Lagging_Current_Reactive.Power_kVarh',
        'Leading_Current_Reactive_Power_kVarh', 'CO2(tCO2)',
        'Lagging_Current_Power_Factor', 'Leading_Current_Power_Factor',
        'NSM', 'WeekStatus', 'Day_of_week', 'Load_Type'
    ]
    
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        return False, f"Missing columns: {missing_columns}"
    
    # Check data types
    numeric_columns = [
        'Usage_kWh', 'Lagging_Current_Reactive.Power_kVarh',
        'Leading_Current_Reactive_Power_kVarh', 'CO2(tCO2)',
        'Lagging_Current_Power_Factor', 'Leading_Current_Power_Factor', 'NSM'
    ]
    
    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            return False, f"Column {col} should be numeric"
    
    # Check target values
    expected_targets = {'Light_Load', 'Medium_Load', 'Maximum_Load'}
    actual_targets = set(df['Load_Type'].unique())
    
    if not actual_targets.issubset(expected_targets):
        return False, f"Invalid Load_Type values: {actual_targets - expected_targets}"
    
    return True, "Data validation passed"
