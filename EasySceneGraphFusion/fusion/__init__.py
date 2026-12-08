"""Public API for scene-graph matching, comparison, standardisation, and fusion.

Modules:
    fusion: Object matching and multi-source scene-graph merging.
    matching: Shared pair scoring and one-to-one object matching.
    comparison: Object and relationship comparison with Dice similarity.
    standardiser: Label normalisation and graph element blacklisting.
    wordnet: WordNet lookup, hierarchy, and semantic similarity helpers.
"""

from .fusion import FusionConfig, SceneGraphFusion
from .matching import ObjectMatch, match_graphs, match_objects
from ..core.io import (
    load_coco_detections,
    load_scene_graph_json,
    load_scene_graphs_json,
    load_visual_genome,
    save_scene_graph_json,
    scene_graph_to_dict,
)
from .standardiser import Standardiser
from .comparison import compare_paths, compare_scene_graphs, compare_triplet_f1
from .wordnet import WuPalmerStandardiser

__all__ = [
    "FusionConfig",
    "ObjectMatch",
    "SceneGraphFusion",
    "match_graphs",
    "match_objects",
    "Standardiser",
    "WuPalmerStandardiser",
    "load_coco_detections",
    "load_scene_graph_json",
    "load_scene_graphs_json",
    "load_visual_genome",
    "save_scene_graph_json",
    "scene_graph_to_dict",
    "comparison",
    "compare_paths",
    "compare_scene_graphs",
    "compare_triplet_f1",
]
