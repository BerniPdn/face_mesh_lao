import numpy as np
from scipy.signal import welch

class PowerExpectralDensity():

    def __init__(self):
        pass

    def get_psd(self, X: np.ndarray, sfreq: int = 30):
        # X = |n_epochs| x |n_components| x |n_frames|

        freq_bands = {f'{i}': (i, i + 1) for i in range(14)}
        freq_bands['full'] = (0, 14)

        psd_res = {}
        freqs, psd = welch(X, fs=sfreq, axis=-1, nperseg=None)
        for band, (fmin, fmax) in freq_bands.items():
            # Create a mask for the desired frequency band
            freq_mask = (freqs >= fmin) & (freqs <= fmax)
            # Select PSD values within the frequency band
            psd_band = psd[..., freq_mask]
            # Average over frequencies within the band
            psd_mean = psd_band.mean(axis=-1)  # Shape: (n_epochs, n_components)
            # Compute statistics over components and epochs
            psd_res[band + '__mean_mean'] = psd_mean.mean(axis=1).mean()
            psd_res[band + '__mean_std'] = psd_mean.mean(axis=1).std()
            psd_res[band + '__std_mean'] = psd_mean.std(axis=1).mean()
            psd_res[band + '__std_std'] = psd_mean.std(axis=1).std()

        return psd_res
