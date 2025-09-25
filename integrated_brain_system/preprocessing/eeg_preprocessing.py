import numpy as np
from scipy.signal import butter, lfilter

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=8.0, highcut=30.0, fs=128.0, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    return lfilter(b, a, data)

def preprocess_eeg(raw_eeg_signal, fs=128):
    """
    Preprocess EEG signals with bandpass filtering

    Args:
        raw_eeg_signal: numpy array of shape (channels, time)
        fs: sampling frequency

    Returns:
        filtered: bandpass filtered EEG data
    """
    filtered = np.array([bandpass_filter(chan, fs=fs) for chan in raw_eeg_signal])
    return filtered

def extract_eeg_epochs(eeg_data, epoch_length=1.0, fs=128, overlap=0.5):
    """
    Extract epochs from continuous EEG data

    Args:
        eeg_data: preprocessed EEG data (channels, time)
        epoch_length: epoch length in seconds
        fs: sampling frequency
        overlap: overlap between epochs (0-1)

    Returns:
        epochs: array of shape (n_epochs, channels, epoch_samples)
    """
    epoch_samples = int(epoch_length * fs)
    step_samples = int(epoch_samples * (1 - overlap))

    n_epochs = (eeg_data.shape[1] - epoch_samples) // step_samples + 1
    epochs = []

    for i in range(n_epochs):
        start_idx = i * step_samples
        end_idx = start_idx + epoch_samples
        epoch = eeg_data[:, start_idx:end_idx]
        epochs.append(epoch)

    return np.array(epochs)

def normalize_eeg(eeg_data):
    """
    Z-score normalization for EEG data
    """
    return (eeg_data - np.mean(eeg_data)) / (np.std(eeg_data) + 1e-8)
