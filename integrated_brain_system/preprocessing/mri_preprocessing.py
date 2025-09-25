import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

def load_nifti(path):
    img = nib.load(path)
    return img.get_fdata()

def normalize_img(img):
    return (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)

def resize_img(img, target_size=(256, 256)):
    img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).float()
    resized = F.interpolate(img_tensor, size=target_size, mode='bilinear', align_corners=False)
    return resized.squeeze().numpy()

def preprocess_mri(t1_path, flair_path):
    """
    Preprocess T1 and FLAIR MRI images for fusion

    Args:
        t1_path: Path to T1-weighted image
        flair_path: Path to FLAIR image

    Returns:
        combined: Stacked and preprocessed images (2, H, W)
    """
    t1_img = load_nifti(t1_path)
    flair_img = load_nifti(flair_path)

    # Extract middle slice if 3D
    if len(t1_img.shape) == 3:
        middle_slice = t1_img.shape[2] // 2
        t1_img = t1_img[:, :, middle_slice]
        flair_img = flair_img[:, :, middle_slice]

    t1_norm = normalize_img(t1_img)
    flair_norm = normalize_img(flair_img)

    t1_resized = resize_img(t1_norm)
    flair_resized = resize_img(flair_norm)

    combined = np.stack([t1_resized, flair_resized], axis=0)
    return combined

def preprocess_mri_batch(mri_paths, target_size=(256, 256)):
    """
    Batch preprocess multiple MRI pairs
    """
    batch_data = []
    for t1_path, flair_path in mri_paths:
        processed = preprocess_mri(t1_path, flair_path)
        batch_data.append(processed)
    return np.array(batch_data)
