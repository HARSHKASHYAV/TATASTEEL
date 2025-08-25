import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.model_selection import cross_val_score
import xgboost as xgb
import time
import warnings
warnings.filterwarnings('ignore')

def get_model_config():
    """
    Get configuration for all models
    """
    return {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=5000, random_state=42),
            'params': {
                'max_iter': 5000,
                'random_state': 42,
                'solver': 'lbfgs'
            }
        },
        'Random Forest': {
            'model': RandomForestClassifier(n_estimators=100, random_state=42),
            'params': {
                'n_estimators': 100,
                'max_depth': 10,
                'min_samples_split': 2,
                'min_samples_leaf': 1,
                'random_state': 42
            }
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
            'params': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'random_state': 42
            }
        },
        'SVM': {
            'model': SVC(kernel='rbf', random_state=42, probability=True),
            'params': {
                'kernel': 'rbf',
                'C': 1.0,
                'gamma': 'scale',
                'random_state': 42,
                'probability': True
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 3,
                'random_state': 42
            }
        }
    }

def train_single_model(model, X_train, X_test, y_train, y_test, model_name, cv_folds=5):
    """
    Train a single model and return results
    """
    start_time = time.time()
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, average='weighted')
    test_recall = recall_score(y_test, y_test_pred, average='weighted')
    test_f1 = f1_score(y_test, y_test_pred, average='weighted')
    
    # Cross validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')
    
    # Classification report
    class_report = classification_report(y_test, y_test_pred)
    
    training_time = time.time() - start_time
    
    results = {
        'model_name': model_name,
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'test_precision': test_precision,
        'test_recall': test_recall,
        'test_f1': test_f1,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'classification_report': class_report,
        'training_time': training_time,
        'predictions': y_test_pred
    }
    
    return model, results

def train_all_models(X_train, X_test, y_train, y_test, 
                    selected_models=None, cv_folds=5, progress_callback=None):
    """
    Train all selected models and return results
    """
    model_configs = get_model_config()
    
    if selected_models is None:
        selected_models = list(model_configs.keys())
    
    models = {}
    results = {}
    
    total_models = len(selected_models)
    
    for i, model_name in enumerate(selected_models):
        if progress_callback:
            progress_callback(i, total_models, model_name)
        
        print(f"Training {model_name}...")
        
        # Get model configuration
        model_config = model_configs[model_name]
        model = model_config['model']
        
        # Train model
        trained_model, model_results = train_single_model(
            model, X_train, X_test, y_train, y_test, model_name, cv_folds
        )
        
        models[model_name] = trained_model
        results[model_name] = model_results
        
        print(f"{model_name} - Test Accuracy: {model_results['test_accuracy']:.4f}")
    
    if progress_callback:
        progress_callback(total_models, total_models, "Completed")
    
    return models, results

def get_best_model(results):
    """
    Get the best performing model based on test accuracy
    """
    best_model_name = max(results.keys(), key=lambda x: results[x]['test_accuracy'])
    return best_model_name, results[best_model_name]

def compare_models(results):
    """
    Create a comparison dataframe of all models
    """
    comparison_data = []
    
    for model_name, result in results.items():
        comparison_data.append({
            'Model': model_name,
            'Train Accuracy': result['train_accuracy'],
            'Test Accuracy': result['test_accuracy'],
            'Precision': result['test_precision'],
            'Recall': result['test_recall'],
            'F1-Score': result['test_f1'],
            'CV Mean': result['cv_mean'],
            'CV Std': result['cv_std'],
            'Training Time (s)': result['training_time']
        })
    
    return pd.DataFrame(comparison_data).sort_values('Test Accuracy', ascending=False)
