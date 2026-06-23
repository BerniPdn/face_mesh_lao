import numpy as np

from src.utils import logger


def Epoching(X: np.ndarray, fps: int, epoch_length: int, step: int) -> np.ndarray:
    '''
        @brief: Divide the X = (n_components, n_frames) into epochs of length epoch_length (in seconds)
        with overlap caused by the step (in seconds).
    '''

    # number of frames in the epoch
    epoch_length = epoch_length * fps
    step_length = step * fps

    # throw error if total length is smaller than 0.7 * epoch_length
    if X.shape[1] < 0.7 * epoch_length:
        logger.warning('Not enought signal to epoch. The total length of the signal is smaller than 0.7 * epoch_length')
        return np.array([X])

    epochs = []
    for i in range(0, max(X.shape[1] - epoch_length, 1), step_length):
        epochs.append(X[:, i:i + epoch_length])

    return np.array(epochs)
