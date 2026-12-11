import numpy as np
from scipy.signal import butter, lfilter

def apply_hardware_distortion(signal, snr_db=15, rng=None):
    signal = np.asarray(signal, dtype=np.float64)


    snr_linear = 10 ** (snr_db / 10)
    signal_power = np.mean(signal ** 2) + 1e-12
    noise_power = signal_power / snr_linear
    if rng is not None:
        noise = rng.normal(0, np.sqrt(noise_power), signal.shape)
    else:
        noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    distorted = signal + noise


    std = np.std(distorted) + 1e-12
    distorted = np.clip(distorted, -2.5 * std, 2.5 * std)


    b, a = butter(4, 0.8, btype='low')
    distorted = lfilter(b, a, distorted)

    return distorted.astype(np.float32)
