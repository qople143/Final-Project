# Data Exploration Notebook

## This notebook is for exploring PhysioNet EEG and BraTS MRI datasets

### Cell 1: Setup
```python
import os
import numpy as np
import nibabel as nib
import mne
import matplotlib.pyplot as plt
```

### Cell 2: Load EEG Data
```python
physionet_file = './data/raw/physionet/eegmmidb/S001R01.edf'
raw_eeg = mne.io.read_raw_edf(physionet_file, preload=True)
print(raw_eeg.info)
raw_eeg.plot(start=0, duration=10, n_channels=10)
```

### Cell 3: Load MRI Data
```python
brats_t1_file = './data/raw/brats20/BraTS20_Training_001/BraTS20_Training_001_t1.nii.gz'
t1_img = nib.load(brats_t1_file)
t1_data = t1_img.get_fdata()
middle_slice = t1_data.shape[2] // 2
plt.imshow(t1_data[:, :, middle_slice], cmap='gray')
plt.title("BraTS T1 Middle Axial Slice")
plt.show()
```
