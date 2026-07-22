# 3D Apartment Room Extraction

A Computer Vision pipeline for extracting room layouts from oblique 3D apartment renderings.

The goal of the project is to identify visible room regions, estimate their boundaries, compute relative room areas, and export the results as structured polygon data.

---

## Pipeline

```
Input image
        │
        ▼
Wall Detection
        │
        ▼
Skeletonization
        │
        ▼
Wall Graph Construction
        │
        ▼
Room Detection
        │
        ▼
Polygon Approximation
        │
        ▼
JSON Export
```

---

## Project Structure

```
app/
│
├── main.py
│
├── core/
│   ├── wall_detection.py
│   ├── skeleton.py
│   ├── graph.py
│   ├── room_detection.py
│   ├── polygonize.py
│   ├── export.py
│   └── utils.py
```

---

## Modules

### wall_detection.py

Detects structural walls using a combination of:

- K-Means color quantization
- Sobel edge detection
- Line Segment Detector (LSD)
- Geometry-based component filtering

Produces a binary wall mask.

---

### skeleton.py

Converts the wall mask into a one-pixel-wide skeleton.

Also detects:

- wall endpoints
- wall junctions

for structural analysis.

---

### graph.py

Builds a graph representation of the wall skeleton.

Each wall intersection becomes a node.

Each wall branch becomes an edge.

---

### room_detection.py

Detects enclosed room regions by:

- flood-filling the exterior,
- extracting enclosed connected components,
- filtering small regions.

Each room receives:

- unique ID
- centroid
- pixel area

---

### polygonize.py

Approximates every detected room by a polygon using OpenCV contour approximation.

---

### export.py

Exports the extracted room information to JSON.

Example output:

```json
{
    "room_count": 6,
    "rooms": [
        {
            "id": 0,
            "area_pixels": 12543,
            "centroid": {
                "x": 210,
                "y": 145
            },
            "vertices": [
                ...
            ]
        }
    ]
}
```

---

## Output

For every processed image the pipeline generates:

- wall detection visualization
- wall skeleton
- wall graph
- detected rooms
- room polygons
- JSON export

---

## Assumptions

The current implementation assumes:

- the background of the image is nearly pure white (values 245–255)
- the wall color is the most frequent color immediately bordering that background
- apartment walls form closed regions
- doors are closed by the upper wall visible in the render
- walls are the dominant structural objects
- one apartment is visible in the image
- rooms are enclosed by visible walls

---

## Limitations

Current limitations include:

- room polygons are contour approximations
- wall detection relies partly on color clustering and may be sensitive to unusual materials or lighting
- perspective distortion is not explicitly rectified

---

## Next Steps

Possible improvements include:

- perspective-aware wall rectification
- robust wall graph optimization
- orthogonal polygon refinement
- automatic wall thickness estimation
- room type classification
- learning-based wall segmentation using a neural network
- graph-based room topology analysis

---

## Result

The pipeline:

- identifies visible room-like regions
- approximates room boundaries
- estimates relative pixel-based room areas
- exports structured polygon data suitable for further processing

## Requirements

- Python 3.10+
- OpenCV
- NumPy
- scikit-image
- SciPy

## Docker

This project is containerized and can be run using Docker Compose.

### Build and Run

Clone the repository. To build and run the container in one step:

```bash
sudo docker compose up --build
```

To run with a specific image:

```bash
sudo docker compose run --rm room-extractor app/data/input2.webp
```