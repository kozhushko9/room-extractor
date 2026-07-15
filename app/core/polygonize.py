import cv2
import numpy as np


def polygonize_rooms(
    room_result,
    epsilon_ratio=0.01
):

    room_masks = room_result["room_masks"]

    polygons = []

    debug = None

    if len(room_masks) > 0:

        h, w = room_masks[0].shape

        debug = np.zeros((h, w, 3), dtype=np.uint8)

    else:

        return {
            "polygons": [],
            "debug": None
        }

    for room_id, mask in enumerate(room_masks):

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            continue

        contour = max(
            contours,
            key=cv2.contourArea
        )

        perimeter = cv2.arcLength(
            contour,
            True
        )

        polygon = cv2.approxPolyDP(
            contour,
            epsilon_ratio * perimeter,
            True
        )

        area = cv2.contourArea(
            polygon
        )

        M = cv2.moments(
            polygon
        )

        if M["m00"] != 0:

            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])

        else:

            cx, cy = polygon[0][0]

        polygons.append({

            "id": room_id,

            "polygon": polygon,

            "area": area,

            "centroid": (cx, cy)

        })

        color = np.random.randint(
            80,
            255,
            3
        ).tolist()

        cv2.drawContours(
            debug,
            [polygon],
            -1,
            color,
            cv2.FILLED
        )

        cv2.drawContours(
            debug,
            [polygon],
            -1,
            (255,255,255),
            2
        )

        for p in polygon.reshape(-1,2):

            cv2.circle(
                debug,
                tuple(p),
                4,
                (0,0,255),
                -1
            )

        cv2.putText(
            debug,
            f"R{room_id}",
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255,255,255),
            2,
            cv2.LINE_AA
        )

    return {

        "polygons": polygons,

        "debug": debug

    }