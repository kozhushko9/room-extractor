import cv2
import numpy as np


def detect_rooms(
    wall_mask,
    min_room_area=1000
):

    h, w = wall_mask.shape

    # Flood fill exterior
    flood = wall_mask.copy()

    flood_mask = np.zeros(
        (h + 2, w + 2),
        np.uint8
    )

    cv2.floodFill(
        flood,
        flood_mask,
        (0, 0),
        128
    )

    # Interior = everything not reached by flood
    rooms = np.zeros_like(wall_mask)

    rooms[(flood == 0)] = 255

    # Connected components
    n, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(
            rooms,
            connectivity=8
        )

    room_masks = []

    room_info = []

    debug = np.zeros(
        (h, w, 3),
        dtype=np.uint8
    )

    for label in range(1, n):

        area = stats[label, cv2.CC_STAT_AREA]

        if area < min_room_area:
            continue

        mask = np.zeros_like(wall_mask)

        mask[labels == label] = 255

        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is not None:
            hierarchy = hierarchy[0]

            for i in range(len(contours)):
                # --- Simplify contour here ---
                epsilon = 0.01 * cv2.arcLength(contours[i], True)
                approx = cv2.approxPolyDP(contours[i], epsilon, True)

                parent = hierarchy[i][3]

                # child contour = hole
                if parent != -1:
                    cv2.drawContours(
                        mask,
                        [approx],   # use simplified polygon
                        -1,
                        255,
                        cv2.FILLED
                    )

        color = np.random.randint(
            50,
            255,
            3
        ).tolist()

        debug[
            mask > 0
        ] = color

        cx = int(centroids[label][0])
        cy = int(centroids[label][1])

        cv2.putText(
            debug,
            str(len(room_masks)),
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        area = cv2.countNonZero(mask)

        room_masks.append(mask)

        room_info.append({

            "id": len(room_masks) - 1,

            "area": int(area),

            "centroid": (cx, cy)

        })

    return {

        "room_masks": room_masks,

        "room_info": room_info,

        "label_image": labels,

        "debug": debug

    }