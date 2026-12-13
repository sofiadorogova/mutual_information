"""Marginal entropies for a Gaussian predictor with independent additive noise."""

import numpy as np

NOISE_NAMES = ("Gaussian", "Laplace", "Uniform")


def _entropy(pdf, step):
    return -step * np.sum(pdf * np.log(np.maximum(pdf, 1e-300)), axis=1)


def noise_entropies(rho):
    """Return h(eps) and h(Y) in NOISE_NAMES order for the grid from 0 to 0.99."""
    # Midpoint cells put both boundaries of the uniform density on cell edges.
    du = np.sqrt(3) / 1024
    u = (np.arange(-32768, 32768) + 0.5) * du
    noise_pdf = np.array(
        [
            np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi),
            np.exp(-np.sqrt(2) * np.abs(u)) / np.sqrt(2),
            (np.abs(u) < np.sqrt(3)) / (2 * np.sqrt(3)),
        ]
    )
    noise_pdf /= noise_pdf.sum(axis=1, keepdims=True) * du
    h_eps = _entropy(noise_pdf, du)
    h_y = np.empty((len(NOISE_NAMES), len(rho)))

    # Convolve in noise units, Z = Y / sigma. Padding prevents circular wraparound.
    fft_size = 2 * len(u)
    noise_fft = np.fft.rfft(noise_pdf, n=fft_size)
    for k, r in enumerate(rho):
        if r == 0:
            h_y[:, k] = h_eps
            continue
        sigma = np.sqrt(1 - r**2)
        tau = r / sigma
        kernel = np.exp(-0.5 * (u / tau) ** 2) / (tau * np.sqrt(2 * np.pi))
        kernel_fft = np.fft.rfft(kernel, n=fft_size)
        pdf_z = np.fft.irfft(noise_fft * kernel_fft, n=fft_size) * du
        pdf_z = np.maximum(pdf_z, 0)
        pdf_z /= pdf_z.sum(axis=1, keepdims=True) * du
        h_y[:, k] = _entropy(pdf_z, du) + np.log(sigma)

    return h_eps, h_y
