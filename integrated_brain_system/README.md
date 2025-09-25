# Integrated Brain Analysis System

A comprehensive multi-modal brain analysis system combining EEG motor imagery classification and MRI segmentation with advanced fusion techniques.

## 🧠 Project Overview

This system integrates:
- **EEG Motor Imagery Classification**: Analyzing functional brain activity from PhysioNet dataset
- **MRI Fusion Segmentation**: Structural brain analysis using T1 and FLAIR images from BraTS 2020
- **Multi-modal Fusion**: Combining structural and functional information for comprehensive analysis

## 📁 Project Structure

```
integrated_brain_system/
├── data/                    # Dataset storage
├── notebooks/               # Jupyter notebooks for exploration and modeling
├── models/                  # Model architectures
├── preprocessing/           # Data preprocessing pipelines
├── metrics/                 # Evaluation metrics
├── scripts/                 # Training and validation scripts
├── api/                     # FastAPI server
├── config/                  # Configuration files
├── models_saved/            # Trained model checkpoints
└── results/                 # Output and visualization
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
- Download PhysioNet EEG Motor Movement/Imagery dataset
- Download BraTS 2020 dataset
- Place raw data in `data/raw/` folders

### 3. Explore Data
```bash
jupyter notebook notebooks/01_exploration/data_exploration_template.md
```

### 4. Train Models
```bash
python scripts/train.py --model both
```

### 5. Run API Server
```bash
python api/integrated_api.py
```

## 🔧 Model Architectures

### MRI Segmentation Model
- **EnhancedFusionSegNet**: Dual-branch architecture with channel attention
- **Input**: T1 and FLAIR MRI images (2-channel, 256x256)
- **Output**: Segmentation mask
- **Features**: Channel attention mechanism, skip connections

### EEG Classification Model
- **EEGMotorImageryNet**: Multi-layer perceptron for motor imagery classification
- **Input**: Preprocessed EEG signals (320 features)
- **Output**: 3-class prediction (Left Hand, Right Hand, Rest)
- **Features**: Dropout regularization, feature extraction

## 📊 Performance Metrics

### MRI Segmentation
- **Dice Coefficient**: Measures overlap between prediction and ground truth
- **IoU Score**: Intersection over Union
- **Spatial Frequency**: Image quality metric
- **Entropy**: Information content measure

### EEG Classification
- **Accuracy**: Classification accuracy
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification results

## 🌐 API Endpoints

### MRI Segmentation
```
POST /predict/mri/
- Input: T1 and FLAIR NIfTI files
- Output: Segmentation mask and metrics
```

### EEG Classification
```
POST /predict/eeg/
- Input: EEG signal data (JSON array)
- Output: Predicted class and confidence
```

### Integrated Analysis
```
POST /predict/integrated/
- Input: EEG data + MRI files
- Output: Combined structural-functional analysis
```

## 🛠️ Configuration

Model hyperparameters and training settings can be adjusted in `config/` files:
- `eeg_config.yaml`: EEG model settings
- `mri_config.yaml`: MRI model settings  
- `fusion_config.yaml`: Multi-modal fusion settings

## 📚 Datasets

### PhysioNet EEG
- **Source**: PhysioNet EEG Motor Movement/Imagery Database
- **Tasks**: Motor imagery classification
- **Channels**: 64-channel EEG
- **Classes**: Left hand, Right hand, Rest

### BraTS 2020
- **Source**: Brain Tumor Segmentation Challenge 2020
- **Modalities**: T1, T2, FLAIR, T1ce
- **Task**: Brain tumor segmentation
- **Resolution**: Variable (typically 240x240x155)

## 🧪 Experiments and Results

Training logs and experiment results are saved in `results/logs/`.
Model checkpoints are automatically saved in `models_saved/`.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙋‍♀️ Support

For questions and support, please open an issue in the repository.

## 🔬 Research Applications

This integrated system enables:
- **Clinical Decision Support**: Combining structural and functional brain analysis
- **Neurological Research**: Multi-modal brain connectivity studies
- **BCI Development**: Advanced brain-computer interface applications
- **Diagnostic Assistance**: Automated brain pathology detection

## 📈 Future Enhancements

- [ ] Real-time EEG processing
- [ ] 3D MRI segmentation
- [ ] Advanced fusion architectures
- [ ] Clinical validation studies
- [ ] Web-based visualization interface
