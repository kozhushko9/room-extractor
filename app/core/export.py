import json


def export_rooms(
    polygon_result,
    output_path="rooms.json"
):

    rooms = []

    for room in polygon_result["polygons"]:

        polygon = room["polygon"].reshape(-1, 2)

        vertices = []

        for x, y in polygon:

            vertices.append({
                "x": int(x),
                "y": int(y)
            })

        rooms.append({

            "id": room["id"],

            "area_pixels": float(room["area"]),

            "centroid": {

                "x": int(room["centroid"][0]),
                "y": int(room["centroid"][1])

            },

            "vertices": vertices

        })

    data = {

        "room_count": len(rooms),

        "rooms": rooms

    }

    with open(output_path, "w") as f:

        json.dump(
            data,
            f,
            indent=4
        )

    return data