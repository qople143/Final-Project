from fastapi import FastAPI, File, UploadFile
from typing import List
import numpy as np
import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.enhanced_fusion_segnet import EnhancedFusionSegNet
from models.eeg_motor_imagery import EEGMotorImageryNet
from models.multimodal_fusion import MultiModalFusion
from preprocessing.mri_preprocessing import preprocess_mri
from preprocessing.eeg_preprocessing import preprocess_eeg

app = FastAPI(title="Integrated Brain Analysis System")

# Initialize models
mri_model = EnhancedFusionSegNet()
eeg_model = EEGMotorImageryNet()
fusion_model = MultiModalFusion()

# Set models to evaluation mode
mri_model.eval()
eeg_model.eval()
fusion_model.eval()

@app.get("/")
async def root():
    return {"message": "Integrated Brain Analysis System API"}

@app.post("/predict/mri/")
async def predict_mri(t1_file: UploadFile = File(...), flair_file: UploadFile = File(...)):
    """
    Predict MRI segmentation from T1 and FLAIR images
    """
    # Save uploaded files temporarily
    t1_path = f"temp_t1_{t1_file.filename}"
    flair_path = f"temp_flair_{flair_file.filename}"

    with open(t1_path, "wb") as f:
        f.write(await t1_file.read())
    with open(flair_path, "wb") as f:
        f.write(await flair_file.read())

    try:
        # Preprocess
        input_data = preprocess_mri(t1_path, flair_path)
        input_tensor = torch.tensor(input_data).unsqueeze(0).float()

        # Predict
        with torch.no_grad():
            output = mri_model(input_tensor)
            prediction = torch.sigmoid(output).squeeze().numpy()

        return {
            "segmentation_mask": prediction.tolist(),
            "shape": prediction.shape
        }

    finally:
        # Clean up temporary files
        if os.path.exists(t1_path):
            os.remove(t1_path)
        if os.path.exists(flair_path):
            os.remove(flair_path)

@app.post("/predict/eeg/")
async def predict_eeg(eeg_data: List[List[float]]):
    """
    Predict motor imagery class from EEG data
    """
    # Convert to numpy array
    eeg_array = np.array(eeg_data)

    # Preprocess
    preprocessed = preprocess_eeg(eeg_array)
    input_tensor = torch.tensor(preprocessed).flatten().unsqueeze(0).float()

    # Predict
    with torch.no_grad():
        output = eeg_model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(output, dim=1).item()
        confidence = torch.max(probabilities, dim=1)[0].item()

    class_names = ['Left Hand', 'Right Hand', 'Rest']

    return {
        "prediction": prediction,
        "predicted_class": class_names[prediction],
        "confidence": confidence,
        "probabilities": probabilities.squeeze().tolist()
    }

@app.post("/predict/integrated/")
async def integrated_analysis(
    eeg_data: List[List[float]],
    t1_file: UploadFile = File(...),
    flair_file: UploadFile = File(...)
):
    """
    Perform integrated EEG and MRI analysis
    """
    # Process EEG
    eeg_result = await predict_eeg(eeg_data)

    # Process MRI
    mri_result = await predict_mri(t1_file, flair_file)

    # Combined analysis
    return {
        "eeg_analysis": eeg_result,
        "mri_analysis": mri_result,
        "clinical_correlation": "Structural and functional analysis completed"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
