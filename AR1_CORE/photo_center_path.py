"""Decode a continuous seam from U-Net probabilities for offline evaluation."""

import numpy as np


def center_path_mask(probability, gray, threshold):
    """Return only observed centers along the highest-scoring row-wise path."""
    mask = np.zeros(probability.shape, dtype=bool)
    if np.ptp(gray) < 20 or np.mean(gray >= 253) > .25:
        return mask

    height, width = probability.shape
    columns = np.arange(width)
    steps = np.arange(-6, 7)
    neighbors = columns[:, None] + steps
    inside = (neighbors >= 0) & (neighbors < width)
    neighbors = neighbors.clip(0, width - 1)
    penalties = .06 * abs(steps)

    # Average across three pixels so an isolated peak has less influence.
    padded = np.pad(probability, ((0, 0), (1, 1)), mode='edge')
    support = (padded[:, :-2] + 2 * probability + padded[:, 2:]) / 4
    visible = (probability >= threshold) & (gray < 253)
    reward = np.where(visible, .25 + support - threshold, -.35)

    previous = reward[0]
    parents = np.empty((height, width), dtype=np.intp)
    for row in range(1, height):
        options = np.where(inside, previous[neighbors] - penalties, -np.inf)
        best = options.argmax(axis=1)
        scores = options[columns, best]
        parent = neighbors[columns, best]
        # Reacquire after a long gap without drawing an interpolated line.
        restart = previous.argmax()
        reconnect = previous[restart] - 2
        parents[row] = np.where(scores < reconnect, restart, parent)
        previous = reward[row] + np.maximum(scores, reconnect)

    column = previous.argmax()
    for row in range(height - 1, -1, -1):
        mask[row, column] = visible[row, column]
        if row:
            column = parents[row, column]
    return mask


def supported_center_path(path, mixed_mask, source_mask):
    """Reject detached path points and require corroboration on ambiguous rows."""
    result = path.copy()
    for row, col in zip(*np.nonzero(path)):
        source = np.flatnonzero(source_mask[row])
        mixed = np.flatnonzero(mixed_mask[row])
        source_unique = source.size and source[-1] - source[0] + 1 == source.size
        mixed_unique = mixed.size and mixed[-1] - mixed[0] + 1 == mixed.size
        if source_unique:
            result[row, col] = abs(col - (source[0] + source[-1]) / 2) <= 5
        else:
            result[row, col] = bool(mixed_unique) and abs(col - (mixed[0] + mixed[-1]) / 2) <= 3
    return result
