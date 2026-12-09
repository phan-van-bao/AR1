"""Synthetic disturbances paired with labels for visible seam pixels."""

import numpy as np
from scipy.ndimage import gaussian_filter


def augment_visibility(records, rng):
    images, labels = [], []
    for record in records:
        image = record['x'].astype(np.float32) / 255
        target = record['y'].copy()
        height, width = image.shape
        y, x = np.ogrid[:height, :width]
        case = rng.integers(6)
        if case == 1:
            image = gaussian_filter(image, rng.uniform(.7, 3))
        elif case in (2, 3, 4):
            sy = rng.uniform(.08, .27) * height
            sx = rng.uniform(.10, .35) * width
            cy, cx = rng.uniform(.15, .85, size=2) * [height, width]
            spot = np.exp(-.5 * (((y-cy)/sy)**2 + ((x-cx)/sx)**2))
            if case == 2:
                image = image + rng.uniform(.75, 1.45) * spot
                target[(image >= 1) & (spot >= .65)] = False
            elif case == 3:
                opacity = rng.uniform(.65, .99) * spot
                image = image * (1-opacity) + .84 * opacity
                target[opacity >= .88] = False
            else:
                reflection = np.exp(-.5 * ((x-cx-.45*(y-cy))/sx*.35**-1)**2)
                image = image + rng.uniform(.18, .85) * reflection
                target[(image >= 1) & (reflection >= .85)] = False
        elif case == 5:
            image *= rng.uniform(.12, .65)
        images.append(np.clip(image, 0, 1))
        labels.append(target)
    return np.stack(images), np.stack(labels)
