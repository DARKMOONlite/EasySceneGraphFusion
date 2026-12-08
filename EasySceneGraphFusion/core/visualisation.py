"""Draw scene graph networks with Matplotlib or overlay them on Pillow images."""

from __future__ import annotations

import math
from collections import defaultdict
from random import random

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from PIL import Image, ImageDraw, ImageFont

from .classes import SceneGraph, SceneGraphShape
from enum import Enum


PALETTE = (
    (255, 80, 80),
    (80, 160, 255),
    (80, 220, 80),
    (255, 180, 0),
    (200, 80, 255),
    (0, 210, 210),
    (255, 255, 80),
    (255, 100, 180),
)
EDGE_COLOUR = (255, 255, 100)


def visualise_graph(
    graph: SceneGraph,
    node_labels: bool = True,
    edge_labels: bool = True,
    shape: SceneGraphShape = SceneGraphShape.SPRING,
    subsets: dict[str, int] | None = None,
    axis: Axes | None = None,
    show_plot: bool = True,
) -> None:
    """Draw a network diagram, optionally onto an existing Matplotlib axis."""
    network = nx.Graph()
    for obj in graph.objects.values():
        network.add_node(obj.uid, label=obj.best_label)
    for rel in graph.relationships.values():
        network.add_edge(rel.subject_uid, rel.object_uid, label=rel.best_predicate)

    _draw_network(
        network=network, and_node_labels=node_labels, and_edge_labels=edge_labels,
        shape=shape, subsets=subsets, axis=axis, show_plot=show_plot,
    )


def _draw_network(
    network: nx.Graph,
    and_node_labels: bool = True,
    and_edge_labels: bool = True,
    shape: SceneGraphShape = SceneGraphShape.SPRING,
    subsets: dict[str, int] | None = None,
    axis: Axes | None = None,
    show_plot: bool = True,
) -> None:
    colours = [(random() * 0.8, random(), random()) for _ in network.nodes]
    if shape == SceneGraphShape.RANDOM or shape == SceneGraphShape.SPRING or shape == SceneGraphShape.SPIRAL:
        layout = shape(G=network, seed=0)
    if shape == SceneGraphShape.MULTIPARTITE:
        layout = shape(network, subset_key=subsets)
    nx.draw(G=network, pos=layout, ax=axis, node_color=colours)
    if and_node_labels:
        nx.draw_networkx_labels(
            G=network, pos=layout, labels=nx.get_node_attributes(network, "label"), ax=axis,
        )
    if and_edge_labels:
        nx.draw_networkx_edge_labels(
            G=network, pos=layout, edge_labels=nx.get_edge_attributes(network, "label"),
            font_size=5, ax=axis,
        )
    if show_plot:
        plt.show()


def _arrow(draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float]) -> None:
    draw.line((start, end), fill=EDGE_COLOUR, width=2)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if not length:
        return
    unit_x, unit_y = dx / length, dy / length
    base_x, base_y = end[0] - 10 * unit_x, end[1] - 10 * unit_y
    perpendicular_x, perpendicular_y = -4 * unit_y, 4 * unit_x
    draw.polygon(
        (end, (base_x + perpendicular_x, base_y + perpendicular_y),
         (base_x - perpendicular_x, base_y - perpendicular_y)),
        fill=EDGE_COLOUR,
    )


def overlay_graph(graph: SceneGraph, image: Image.Image, font_size: int = 14) -> Image.Image:
    """Return an RGB copy annotated with object boxes and relationships.

    Objects without bounding boxes and their relationships are skipped.
    Neither the graph nor the input image is modified.
    """
    result = image.convert("RGB")
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    objects = [(obj, PALETTE[index % len(PALETTE)])
               for index, obj in enumerate(graph.objects.values()) if obj.bbox]
    by_uid = {obj.uid: obj for obj, _ in objects}

    predicates_by_endpoints = defaultdict(list)
    for relationship in graph.relationships.values():
        predicates_by_endpoints[relationship.subject_uid, relationship.object_uid].append(
            relationship.best_predicate
        )

    for (subject_uid, object_uid), predicates in predicates_by_endpoints.items():
        subject = by_uid.get(subject_uid)
        object_ = by_uid.get(object_uid)
        if not subject or not object_:
            continue
        start, end = subject.bbox.centre, object_.bbox.centre
        _arrow(draw, start, end)
        label = ", ".join(sorted(predicates))
        x, y = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        left, top, right, bottom = draw.textbbox((x, y), label, font=font)
        draw.rectangle((left - 1, top - 1, right + 2, bottom + 2), fill="black")
        draw.text((x, y), label, fill=EDGE_COLOUR, font=font)

    for object_, colour in objects:
        box = object_.bbox
        draw.rectangle((box.x_min, box.y_min, box.x_max, box.y_max), outline=colour, width=2)
        label = object_.best_label
        _, _, _, bottom = draw.textbbox((0, 0), label, font=font)
        x, y = box.x_min, max(0, box.y_min - bottom - 3)
        left, top, right, bottom = draw.textbbox((x, y), label, font=font)
        draw.rectangle((left - 1, top - 1, right + 2, bottom + 2), fill="black")
        draw.text((x, y), label, fill=colour, font=font)

    return result
