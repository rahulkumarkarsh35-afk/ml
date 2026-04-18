import cv2
import numpy as np


def extract_regions(image, heatmap):

    if heatmap.max() <= 1:
        heatmap = heatmap * 255

    heatmap = heatmap.astype("uint8")

    thresh = cv2.threshold(
        heatmap,
        120,
        255,
        cv2.THRESH_BINARY
    )[1]

    kernel = np.ones((5, 5), np.uint8)

    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output = image.copy()

    for c in contours:

        x, y, w, h = cv2.boundingRect(c)

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    return output