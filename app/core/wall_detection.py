import cv2
import numpy as np

def quantize(image, K=10):

    Z = image.reshape((-1, 3)).astype(np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        20,
        1.0
    )

    _, labels, centers = cv2.kmeans(
        Z,
        K,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS
    )

    centers = np.uint8(centers)

    quantized = centers[labels.flatten()].reshape(image.shape)

    return quantized

def estimate_wall_color(quantized):

    background = cv2.inRange(
        quantized,
        (245,245,245),
        (255,255,255)
    )

    expanded = cv2.dilate(
        background,
        np.ones((5,5), np.uint8)
    )

    neighbour = cv2.subtract(
        expanded,
        background
    )

    colors = quantized[neighbour > 0]

    unique, counts = np.unique(
        colors,
        axis=0,
        return_counts=True
    )

    return unique[np.argmax(counts)]

def wall_candidates(quantized):

    wall_color = estimate_wall_color(quantized)

    mask = np.all(
        quantized == wall_color,
        axis=2
    ).astype(np.uint8)

    return mask * 255

def edge_confidence(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gx = cv2.Sobel(gray, cv2.CV_32F,1,0)
    gy = cv2.Sobel(gray, cv2.CV_32F,0,1)

    mag = cv2.magnitude(gx,gy)

    mag = cv2.normalize(
        mag,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return mag.astype(np.uint8)

def line_confidence(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    lsd = cv2.createLineSegmentDetector(
        refine=cv2.LSD_REFINE_STD
    )

    detected = lsd.detect(gray)

    if detected[0] is None:
        return np.zeros_like(gray)

    lines = detected[0]

    line_mask = np.zeros_like(gray)

    for l in lines:
        x1, y1, x2, y2 = l.ravel()

        length = np.hypot(x2 - x1, y2 - y1)

        if length < 50:     # ignore very short lines
            continue

        cv2.line(
            line_mask,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            255,
            2
        )

    return line_mask

def wall_score(candidate, edges, line_mask):

    color = candidate.astype(np.float32) / 255.0

    edge = edges.astype(np.float32) / 255.0

    line = line_mask.astype(np.float32) / 255.0

    score = (
        0.5 * color +
        0.3 * line +
        0.2 * edge
    )

    score = np.clip(score * 255, 0, 255)

    score = score.astype(np.uint8)

    _, score = cv2.threshold(
        score,
        120,
        255,
        cv2.THRESH_BINARY
    )

    return score

def cleanup(mask):

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    clean = np.zeros_like(mask)

    for i in range(1, n):

        area = stats[i, cv2.CC_STAT_AREA]

        if area > 10000:
            clean[labels == i] = 255

    return clean

def detect_wall_mask(image):

    debug = {}

    quantized = quantize(image)

    debug["01_quantized"] = quantized

    candidate = wall_candidates(quantized)

    debug["02_candidate"] = candidate

    edges = edge_confidence(image)

    debug["03_edges"] = edges

    line_mask = line_confidence(image)

    debug["04_lines"] = line_mask

    score = wall_score(
        candidate,
        edges,
        line_mask
    )

    debug["05_score"] = score

    clean = cleanup(score)

    debug["06_clean"] = clean

    return clean, debug