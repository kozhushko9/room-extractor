import cv2
import numpy as np
from collections import deque

# 8-connected neighbours

NEIGHBOURS = [
    (-1, -1), (0, -1), (1, -1),
    (-1,  0),          (1,  0),
    (-1,  1), (0,  1), (1,  1)
]

def is_node(point, node_lookup):
    return point in node_lookup

def get_neighbours(point, skeleton):

    x, y = point

    h, w = skeleton.shape

    neighbours = []

    for dx, dy in NEIGHBOURS:

        nx = x + dx
        ny = y + dy

        if nx < 0 or ny < 0:
            continue

        if nx >= w or ny >= h:
            continue

        if skeleton[ny, nx] > 0:
            neighbours.append((nx, ny))

    return neighbours

def trace_edge(start_node,
               next_pixel,
               skeleton,
               node_lookup,
               visited):

    path = [start_node]

    previous = start_node
    current = next_pixel

    while True:

        path.append(current)

        visited.add((previous, current))
        visited.add((current, previous))

        if current in node_lookup:

            end_node = current

            break

        neighbours = get_neighbours(current, skeleton)

        neighbours = [
            p for p in neighbours
            if p != previous
        ]

        if len(neighbours) == 0:

            end_node = current

            break

        previous = current

        current = neighbours[0]

    return end_node, path

def build_graph(skeleton_result):

    skeleton = skeleton_result["skeleton"]

    endpoints = skeleton_result["endpoints"]

    junctions = skeleton_result["junctions"]

    nodes = []

    node_lookup = {}

    idx = 0

    for p in junctions:

        point = tuple(map(int, p))

        nodes.append({
            "id": idx,
            "point": point,
            "type": "junction"
        })

        node_lookup[point] = idx

        idx += 1

    for p in endpoints:

        point = tuple(map(int, p))

        if point in node_lookup:
            continue

        nodes.append({
            "id": idx,
            "point": point,
            "type": "endpoint"
        })

        node_lookup[point] = idx

        idx += 1

    graph = {
        n["id"]: [] for n in nodes
    }

    edges = []

    visited = set()

    for node in nodes:

        start_point = node["point"]

        neighbours = get_neighbours(
            start_point,
            skeleton
        )

        for neighbour in neighbours:

            if (start_point, neighbour) in visited:
                continue

            end_point, pixels = trace_edge(
                start_point,
                neighbour,
                skeleton,
                node_lookup,
                visited
            )

            if end_point not in node_lookup:
                continue

            start_id = node_lookup[start_point]
            end_id = node_lookup[end_point]

            if start_id == end_id:
                continue

            dx = end_point[0] - start_point[0]
            dy = end_point[1] - start_point[1]

            length = np.hypot(dx, dy)

            angle = np.degrees(
                np.arctan2(dy, dx)
            )

            edge = {
                "start": start_id,
                "end": end_id,
                "pixels": pixels,
                "length": float(length),
                "direction": (dx, dy),
                "angle": float(angle)
            }

            edges.append(edge)

            graph[start_id].append(end_id)
            graph[end_id].append(start_id)

    debug = cv2.cvtColor(
        skeleton,
        cv2.COLOR_GRAY2BGR
    )

    for edge in edges:

        pts = edge["pixels"]

        for p1, p2 in zip(pts[:-1], pts[1:]):

            cv2.line(
                debug,
                p1,
                p2,
                (0, 255, 255),
                1
            )

    for node in nodes:

        x, y = node["point"]

        if node["type"] == "junction":
            color = (255, 0, 0)
        else:
            color = (0, 0, 255)

        cv2.circle(
            debug,
            (x, y),
            4,
            color,
            -1
        )

        cv2.putText(
            debug,
            str(node["id"]),
            (x + 4, y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    return {
        "nodes": nodes,           # list of dicts
        "edges": edges,           # list of dicts with rich info
        "graph": graph,           # adjacency list (for graph algorithms)
        "debug": debug            # visualization image
    }