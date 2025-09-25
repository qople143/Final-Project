import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiModalFusion(nn.Module):
    def __init__(self, eeg_features=64, mri_features=256):
        super(MultiModalFusion, self).__init__()
        self.fusion_layer = nn.Linear(eeg_features + mri_features, 128)
        self.classifier = nn.Linear(128, 1)

    def forward(self, eeg_features, mri_features):
        # Flatten MRI features if needed
        if len(mri_features.shape) > 2:
            mri_features = F.adaptive_avg_pool2d(mri_features, (1, 1)).flatten(1)

        # Concatenate features
        combined = torch.cat([eeg_features, mri_features], dim=1)
        fused = F.relu(self.fusion_layer(combined))
        output = self.classifier(fused)
        return output
