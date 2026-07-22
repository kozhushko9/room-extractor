from pathlib import Path
import cv2
import argparse

from core.export import export_rooms
from core.graph import build_graph
from core.polygonize import polygonize_rooms
from core.room_detection import detect_rooms
from core.skeleton import process_skeleton
from core.utils import make_debug_montage
from core.wall_detection import detect_wall_mask

def parse_args():
    """Configures and processes command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Process architectural floor plans to detect walls and rooms."
    )
    
    # Required positional argument
    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the input floor plan image (e.g., app/data/input.webp)"
    )
    
    # Optional argument with a default value
    parser.add_argument(
        "-o", "--output-dir",
        type=Path,
        default=Path("app/output"),
        help="Root directory where output results will be saved (Default: app/output)"
    )
    
    return parser.parse_args()

def main():
    args = parse_args()   # Parse CLI arguments

    # Validate input path
    if not args.image_path.exists():
        raise FileNotFoundError(f"Input image not found: {args.image_path}")

    # Load image
    image = cv2.imread(args.image_path)
    if image is None:
        raise RuntimeError(f"Failed to decode image: {args.image_path}")

    # Image-specific output directory
    output_dir = args.output_dir / args.image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process pipeline
    wall_mask, wall_debug = detect_wall_mask(image)
    skeleton_result = process_skeleton(wall_mask)
    graph_result = build_graph(skeleton_result)
    room_result = detect_rooms(wall_mask)
    polygon_result = polygonize_rooms(room_result)

    # Export data
    export_rooms(polygon_result, output_dir / "rooms.json")

    # Map debug visual outputs
    debug_views = {
        "01_wall_pipeline": make_debug_montage(wall_debug),
        "02_skeleton": skeleton_result["debug"],
        "03_graph": graph_result["debug"],
        "04_rooms": room_result["debug"],
        "05_polygons": polygon_result["debug"],
    }

    # Save results
    for name, img in debug_views.items():

        if img is None:
            print(f"{name}: None")
            continue

        if img.size == 0:
            print(f"{name}: empty")
            continue

        cv2.imwrite(
            str(output_dir / f"{name}.png"),
            img
        )

if __name__ == "__main__":
    main()
