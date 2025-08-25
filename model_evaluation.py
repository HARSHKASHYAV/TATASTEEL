import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

def plot_confusion_matrix(y_true, y_pred, model_name, class_names=None):
    """
    Plot confusion matrix for a model
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if class_names is None:
        class_names = ['Light_Load', 'Maximum_Load', 'Medium_Load']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    
    ax.set_title(f'Confusion Matrix - {model_name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    
    plt.tight_layout()
    return fig

def plot_feature_importance(model, feature_names, model_name, top_n=10):
    """
    Plot feature importance for tree-based models
    """
    if not hasattr(model, 'feature_importances_'):
        return None
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Select top N features
    top_indices = indices[:top_n]
    top_features = [feature_names[i] for i in top_indices]
    top_importances = importances[top_indices]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(range(len(top_features)), top_importances)
    
    ax.set_title(f'Feature Importance - {model_name}')
    ax.set_xlabel('Features')
    ax.set_ylabel('Importance')
    ax.set_xticks(range(len(top_features)))
    ax.set_xticklabels(top_features, rotation=45, ha='right')
    
    # Add value labels on bars
    for bar, importance in zip(bars, top_importances):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{importance:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    return fig

def evaluate_models(models, X_test, y_test, class_names=None):
    """
    Evaluate all models and return comprehensive results
    """
    if class_names is None:
        class_names = ['Light_Load', 'Maximum_Load', 'Medium_Load']
    
    evaluation_results = {}
    
    for model_name, model in models.items():
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        results = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'predictions': y_pred,
            'prediction_probabilities': y_pred_proba,
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, target_names=class_names)
        }
        
        evaluation_results[model_name] = results
    
    return evaluation_results

def plot_model_comparison(results):
    """
    Plot comparison of model performance
    """
    models = list(results.keys())
    metrics = ['test_accuracy', 'test_precision', 'test_recall', 'test_f1']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        
        bars = axes[i].bar(models, values, color=plt.cm.Set3(np.arange(len(models))))
        axes[i].set_title(f'{metric.replace("test_", "").replace("_", " ").title()}')
        axes[i].set_ylabel('Score')
        axes[i].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # Rotate x-axis labels if they're too long
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    return fig

def create_performance_summary(results):
    """
    Create a summary table of model performance
    """
    summary_data = []
    
    for model_name, result in results.items():
        summary_data.append({
            'Model': model_name,
            'Accuracy': f"{result['test_accuracy']:.4f}",
            'Precision': f"{result['test_precision']:.4f}",
            'Recall': f"{result['test_recall']:.4f}",
            'F1-Score': f"{result['test_f1']:.4f}",
            'CV Score': f"{result['cv_mean']:.4f} ± {result['cv_std']:.4f}",
            'Training Time': f"{result['training_time']:.2f}s"
        })
    
    return pd.DataFrame(summary_data)

def plot_roc_curves(models, X_test, y_test, class_names=None):
    """
    Plot ROC curves for multiclass classification
    """
    if class_names is None:
        class_names = ['Light_Load', 'Maximum_Load', 'Medium_Load']
    
    n_classes = len(class_names)
    
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 5))
    if len(models) == 1:
        axes = [axes]
    
    for idx, (model_name, model) in enumerate(models.items()):
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)
            
            # Binarize the output
            y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))
            
            # Compute ROC curve and ROC area for each class
            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            
            for i in range(n_classes):
                fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_score[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
            
            # Plot ROC curves
            for i in range(n_classes):
                axes[idx].plot(fpr[i], tpr[i], 
                              label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
            
            axes[idx].plot([0, 1], [0, 1], 'k--', label='Random')
            axes[idx].set_xlim([0.0, 1.0])
            axes[idx].set_ylim([0.0, 1.05])
            axes[idx].set_xlabel('False Positive Rate')
            axes[idx].set_ylabel('True Positive Rate')
            axes[idx].set_title(f'ROC Curves - {model_name}')
            axes[idx].legend()
            axes[idx].grid(True)
    
    plt.tight_layout()
    return fig
