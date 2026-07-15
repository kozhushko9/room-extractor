import cv2
import numpy as np
import math


def make_debug_montage(debug, cell_size=350):

    imgs = []

    for name, img in debug.items():

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        img = cv2.resize(img, (cell_size, cell_size))

        cv2.putText(
            img,
            name,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        imgs.append(img)

    cols = 3
    rows = math.ceil(len(imgs) / cols)

    blank = np.zeros_like(imgs[0])

    while len(imgs) < rows * cols:
        imgs.append(blank)

    rows_imgs = []

    for r in range(rows):
        rows_imgs.append(
            np.hstack(imgs[r * cols:(r + 1) * cols])
        )

    montage = np.vstack(rows_imgs)

    return montage