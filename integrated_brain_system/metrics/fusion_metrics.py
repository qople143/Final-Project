import numpy as np
import torch
from scipy import ndimage

def dice_coefficient(pred, target, smooth=1e-6):
    """
    Calculate Dice coefficient for segmentation
    """
    pred = pred.flatten()
    target = target.flatten()

    intersection = (pred * target).sum()
    dice = (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return dice

def calculate_entropy(image):
    """Calculate entropy of an image"""
    hist, _ = np.histogram(image, bins=256, range=(0, 1))
    hist = hist / np.sum(hist)
    hist = hist[hist > 0]  # Remove zeros
    entropy = -np.sum(hist * np.log2(hist))
    return entropy

def calculate_spatial_frequency(image):
    """Calculate spatial frequency of an image"""
    # Row frequency
    rf = np.sqrt(np.mean(np.diff(image, axis=0) ** 2))
    # Column frequency  
    cf = np.sqrt(np.mean(np.diff(image, axis=1) ** 2))
    # Spatial frequency
    sf = np.sqrt(rf**2 + cf**2)
    return sf

def calculate_average_gradient(image):
    """Calculate average gradient of an image"""
    # Sobel operators
    sobelx = ndimage.sobel(image, axis=1)
    sobely = ndimage.sobel(image, axis=0)

    # Gradient magnitude
    gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
    avg_gradient = np.mean(gradient_magnitude)
    return avg_gradient

def calculate_fusion_quality_metrics(fused_image, source1=None, source2=None):
    """
    Calculate comprehensive fusion quality metrics
    """
    metrics = {
        'entropy': calculate_entropy(fused_image),
        'spatial_frequency': calculate_spatial_frequency(fused_image),
        'average_gradient': calculate_average_gradient(fused_image)
    }

    if source1 is not None and source2 is not None:
        # Additional metrics requiring source images
        metrics['improvement_factor'] = (
            calculate_entropy(fused_image) / 
            max(calculate_entropy(source1), calculate_entropy(source2))
        )

    return metrics

def iou_score(pred, target, threshold=0.5):
    """Calculate IoU (Intersection over Union) score"""
    pred_binary = (pred > threshold).astype(float)
    target_binary = target.astype(float)

    intersection = np.sum(pred_binary * target_binary)
    union = np.sum(pred_binary) + np.sum(target_binary) - intersection

    if union == 0:
        return 1.0 if intersection == 0 else 0.0

    return intersection / union
