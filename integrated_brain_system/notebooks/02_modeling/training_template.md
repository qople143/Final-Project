# Model Training Notebook

## This notebook demonstrates how to train the integrated models

### Cell 1: Import Dependencies
```python
import sys
sys.path.append('../../')
from models.enhanced_fusion_segnet import EnhancedFusionSegNet
from scripts.train import train_mri_model
```

### Cell 2: Train MRI Model
```python
# Train the MRI segmentation model
train_mri_model()
```

### Cell 3: Minimal Training Example
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.enhanced_fusion_segnet import EnhancedFusionSegNet

# Initialize model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EnhancedFusionSegNet(in_channels=2, num_classes=1).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop would go here
print("Training setup complete!")
```
