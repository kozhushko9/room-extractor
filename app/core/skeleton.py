import cv2
import numpy as np

from scipy.ndimage import convolve
from skimage.morphology import skeletonize


def build_skeleton(wall_mask):
    """
    Produces a 1-pixel-wide wall skeleton.
    """
    binary = wall_mask > 0

    skeleton = skeletonize(binary)

    skeleton = (skeleton.astype(np.uint8)) * 255

    return skeleton

_kernel = np.array([
    [1,1,1],
    [1,10,1],
    [1,1,1]
], dtype=np.uint8)

def neighbour_count(skeleton):

    binary = (skeleton > 0).astype(np.uint8)

    conv = convolve(binary, _kernel)

    neighbours = conv - 10 * binary

    return neighbours

def detect_endpoints(skeleton):

    neighbours = neighbour_count(skeleton)

    ys, xs = np.where(
        (skeleton > 0) &
        (neighbours == 1)
    )

    endpoints = np.stack(
        [xs, ys],
        axis=1
    )

    return endpoints

def detect_junctions(skeleton):

    neighbours = neighbour_count(skeleton)

    ys, xs = np.where(
        (skeleton > 0) &
        (neighbours >= 3)
    )

    junctions = np.stack(
        [xs, ys],
        axis=1
    )

    return junctions

def prune_branches(
        skeleton,
        max_length=15,
        iterations=15):

    skel = skeleton.copy()

    for _ in range(iterations):

        endpoints = detect_endpoints(skel)

        removed = False

        for x, y in endpoints:

            current = (x, y)

            path = []

            previous = None

            while True:

                path.append(current)

                cx, cy = current

                xmin = max(cx - 1, 0)
                xmax = min(cx + 2, skel.shape[1])

                ymin = max(cy - 1, 0)
                ymax = min(cy + 2, skel.shape[0])

                roi = skel[ymin:ymax, xmin:xmax]

                pts = np.argwhere(roi > 0)

                neighbours = []

                for yy, xx in pts:

                    px = xmin + xx
                    py = ymin + yy

                    if (px, py) == current:
                        continue

                    if previous is not None:
                        if (px, py) == previous:
                            continue

                    neighbours.append((px, py))

                if len(neighbours) == 0:
                    break

                if len(neighbours) > 1:
                    break

                previous = current
                current = neighbours[0]

                if len(path) > max_length:
                    break

            if len(path) <= max_length:

                for px, py in path:
                    skel[py, px] = 0

                removed = True

        if not removed:
            break

    return skel

def visualize_skeleton(
        wall_mask,
        skeleton,
        endpoints,
        junctions):

    vis = cv2.cvtColor(
        wall_mask,
        cv2.COLOR_GRAY2BGR
    )

    vis[skeleton > 0] = (0,255,255)

    for x, y in endpoints:
        cv2.circle(
            vis,
            (int(x), int(y)),
            3,
            (0,0,255),
            -1
        )

    for x, y in junctions:
        cv2.circle(
            vis,
            (int(x), int(y)),
            4,
            (255,0,0),
            -1
        )

    return vis

def process_skeleton(wall_mask):

    skeleton = build_skeleton(wall_mask)

    skeleton = prune_branches(skeleton)

    endpoints = detect_endpoints(skeleton)

    junctions = detect_junctions(skeleton)

    debug = visualize_skeleton(
        wall_mask,
        skeleton,
        endpoints,
        junctions
    )

    return {
        "skeleton": skeleton,
        "endpoints": endpoints,
        "junctions": junctions,
        "debug": debug
    }