# Inference and Deployment Notebook

## This notebook shows how to run inference and use the API

### Cell 1: Load Trained Models
```python
import torch
import sys
sys.path.append('../../')
from models.enhanced_fusion_segnet import EnhancedFusionSegNet

# Load trained model
model = EnhancedFusionSegNet()
checkpoint = torch.load('../../models_saved/mri_model_epoch_10.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

### Cell 2: Run API
```python
# Start the FastAPI server
import subprocess
subprocess.run(["python", "../../api/integrated_api.py"])
```

### Cell 3: Test API Endpoints
```python
import requests

# Test EEG endpoint
eeg_data = [[0.1, 0.2, 0.3] * 100]  # Dummy data
response = requests.post("http://localhost:8000/predict/eeg/", json=eeg_data)
print(response.json())
```
