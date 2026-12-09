"""Offline seam segmentation using original and mirror-image predictions."""

import numpy as np
import torch


def consensus_mask(gray, source_model, mixed_model):
    """Fuse probabilities in the original coordinates and reject blank views."""
    if np.ptp(gray) < 20 or np.mean(gray >= 253) > .25:
        return np.zeros(gray.shape, dtype=bool)

    batch = np.stack((gray, gray[:, ::-1])).astype(np.float32) / 255
    tensor = torch.from_numpy(batch[:, None])
    margins = []
    with torch.inference_mode():
        for model, config in (source_model, mixed_model):
            direct, reflected = model(tensor).sigmoid()[:, 0].numpy()
            margins.append((direct + reflected[:, ::-1]) / 2 - config['threshold'])

    source, mixed = margins
    return (2 * source + mixed) >= 0
