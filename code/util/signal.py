import numpy as np
from scipy.fftpack import fft, ifft


def phase_randomize(data: np.ndarray, axis: int = 0, rng=None) -> np.ndarray:
    """Returns a vector of the same size and amplitude spectrum but with shuffled phase information.
    Adapted from https://github.com/brainiak/brainiak/blob/master/brainiak/utils/utils.py
    """

    n_examples, n_samples = data.shape
    if rng is None:
        rng = np.random.default_rng()

    # Get randomized phase shifts
    if n_samples % 2 == 0:
        pos_freq = np.arange(1, n_samples // 2)
        neg_freq = np.arange(n_samples - 1, n_samples // 2, -1)
    else:
        pos_freq = np.arange(1, (n_samples - 1) // 2 + 1)
        neg_freq = np.arange(n_samples - 1, (n_samples - 1) // 2, -1)

    phase_shifts = rng.random(size=(n_examples, len(pos_freq))) * 2 * np.pi

    # Fast Fourier transform along time dimension of data
    fft_data = fft(data, axis=axis)

    # Shift pos and neg frequencies symmetrically, to keep signal real
    # TODO: make these two lines respect the axis argument
    fft_data[:, pos_freq] *= np.exp(1j * phase_shifts)
    fft_data[:, neg_freq] *= np.exp(-1j * phase_shifts)

    # Inverse FFT to put data back in time domain
    shifted_data = np.real(ifft(fft_data, axis=axis))

    return shifted_data
