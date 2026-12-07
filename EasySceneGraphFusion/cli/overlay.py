"""Overlay a canonical scene graph's bounding boxes and relationships on an image.

Usage:
    python -m EasySceneGraphFusion.cli.overlay GRAPH OUTPUT [--images IMAGE_ROOT]
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from PIL import Image

from EasySceneGraphFusion.fusion import SceneGraph, load_scene_graph_json
from EasySceneGraphFusion.visualisation import overlay

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def image_for_graph(graph_path: Path, image_root: Path) -> Path:
    """Find the image with the same filename stem as *graph_path*."""
    # ponytail: one recursive scan per graph; add an index only if large batches need it.
    matches = sorted(
        path for path in image_root.rglob(f"{graph_path.stem}.*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(matches) != 1:
        if not matches:
            raise FileNotFoundError(f"no image named '{graph_path.stem}' below {image_root}")
        raise ValueError(f"multiple images named '{graph_path.stem}' below {image_root}: {matches}")
    return matches[0]


def main() -> None:
    parser = ArgumentParser(description="Overlay a canonical scene graph JSON file on its source image.")
    parser.add_argument("graph", type=Path, help="Scene graph JSON file.")
    parser.add_argument("output", type=Path, help="Annotated output image.")
    parser.add_argument(
        "--images",
        type=Path,
        help="Root folder containing source images (default: the graph's folder).",
    )
    parser.add_argument("--font-size", type=int, default=14)
    args = parser.parse_args()

    if not args.graph.is_file():
        parser.error(f"scene graph not found: {args.graph}")
    image_root = args.images or args.graph.parent
    if not image_root.is_dir():
        parser.error(f"image folder not found: {image_root}")
    try:
        image_path = image_for_graph(args.graph, image_root)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    if args.output.resolve() == image_path.resolve() or (
        args.output.exists() and args.output.samefile(image_path)
    ):
        parser.error("output must not overwrite the source image")

    with Image.open(image_path) as image:
        annotated = overlay(load_scene_graph_json(args.graph), image, args.font_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(args.output)


if __name__ == "__main__":
    main()
