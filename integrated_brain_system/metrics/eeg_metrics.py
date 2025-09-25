import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def calculate_accuracy(y_true, y_pred):
    """Calculate classification accuracy"""
    return accuracy_score(y_true, y_pred)

def calculate_f1_score(y_true, y_pred, average='weighted'):
    """Calculate F1 score"""
    return f1_score(y_true, y_pred, average=average)

def calculate_confusion_matrix(y_true, y_pred):
    """Calculate confusion matrix"""
    return confusion_matrix(y_true, y_pred)

def eeg_classification_report(y_true, y_pred, class_names=None):
    """
    Generate comprehensive classification report for EEG data
    """
    if class_names is None:
        class_names = ['Left Hand', 'Right Hand', 'Rest']

    accuracy = calculate_accuracy(y_true, y_pred)
    f1 = calculate_f1_score(y_true, y_pred)
    cm = calculate_confusion_matrix(y_true, y_pred)

    report = {
        'accuracy': accuracy,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': classification_report(y_true, y_pred, target_names=class_names)
    }

    return report
