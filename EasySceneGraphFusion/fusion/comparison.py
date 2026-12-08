"""Compare scene graphs and JSON trees using object matching and Dice similarity.

Use ``compare_scene_graphs`` for already-standardised graphs or ``compare_paths``
to load and standardise JSON files before comparing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isclose
from pathlib import Path
from typing import Iterable
from uuid import UUID

from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

from EasySceneGraphFusion.core.classes import SceneGraph
from EasySceneGraphFusion.core.labels import distribution_overlap
from EasySceneGraphFusion.core.io import load_scene_graph_json
from EasySceneGraphFusion.fusion.matching import match_graphs
from EasySceneGraphFusion.fusion.wordnet import WuPalmerStandardiser


@dataclass(frozen=True)
class ElementComparison:
    """Data class to store counts and Dice similarity for one scene-graph element type."""

    graph_a_count: int # Number of elements in graph A.
    graph_b_count: int # Number of elements in graph B.
    shared_count: float # Shared elements, or predicate probability mass.

    @property
    def only_in_a(self) -> float:
        return self.graph_a_count - self.shared_count

    @property
    def only_in_b(self) -> float:
        return self.graph_b_count - self.shared_count

    @property
    def similarity(self) -> float:
        total = self.graph_a_count + self.graph_b_count
        return 1.0 if total == 0 else 2 * self.shared_count / total


@dataclass(frozen=True)
class SceneGraphComparison:
    """Data class to store object and relationship comparison results."""

    objects: ElementComparison # Comparison results for objects in the scene graph.
    relationships: ElementComparison # Comparison results for relationships in the scene graph.

    @property
    def overall(self) -> ElementComparison:
        return ElementComparison(
            graph_a_count=self.objects.graph_a_count + self.relationships.graph_a_count,
            graph_b_count=self.objects.graph_b_count + self.relationships.graph_b_count,
            shared_count=self.objects.shared_count + self.relationships.shared_count,
        )

    @property
    def has_differences(self) -> bool: 
        """Whether either graph has unmatched objects or relationships."""
        return not isclose(self.overall.similarity, 1.0, rel_tol=0.0, abs_tol=1e-12)


@dataclass(frozen=True)
class FolderComparison:
    """Data class to aggregate results of comparing matching graphs from two folders."""

    matched_count: int
    graph_a_only_count: int
    graph_b_only_count: int
    changed_count: int
    comparison: SceneGraphComparison


def _find_scene_graph_pairs(
    graph_a_path: Path, graph_b_path: Path
) -> tuple[list[tuple[Path, Path]], int, int]:
    """Return matching JSON pairs and counts of JSON files unique to each path."""
    if graph_a_path.is_file() and graph_b_path.is_file():
        return [(graph_a_path, graph_b_path)], 0, 0
    if not graph_a_path.is_dir() or not graph_b_path.is_dir():
        raise ValueError("Both paths must be JSON files or both paths must be folders.")

    graph_a_files = {
        path.relative_to(graph_a_path): path for path in graph_a_path.rglob("*.json")
    }
    graph_b_files = {
        path.relative_to(graph_b_path): path for path in graph_b_path.rglob("*.json")
    }
    matching_paths = sorted(graph_a_files.keys() & graph_b_files.keys())
    return (
        [(graph_a_files[path], graph_b_files[path]) for path in matching_paths],
        len(graph_a_files.keys() - graph_b_files.keys()),
        len(graph_b_files.keys() - graph_a_files.keys()),
    )


def _aggregate_comparisons(
    comparisons: Iterable[SceneGraphComparison],
    graph_a_only_count: int = 0,
    graph_b_only_count: int = 0,
) -> FolderComparison:
    """Combine individual comparisons and count graphs with differences."""
    comparisons = list(comparisons)
    return FolderComparison(
        matched_count=len(comparisons),
        graph_a_only_count=graph_a_only_count,
        graph_b_only_count=graph_b_only_count,
        changed_count=sum(comparison.has_differences for comparison in comparisons),
        comparison=SceneGraphComparison(
            objects=ElementComparison(
                graph_a_count=sum(
                    comparison.objects.graph_a_count for comparison in comparisons
                ),
                graph_b_count=sum(
                    comparison.objects.graph_b_count for comparison in comparisons
                ),
                shared_count=sum(
                    comparison.objects.shared_count for comparison in comparisons
                ),
            ),
            relationships=ElementComparison(
                graph_a_count=sum(
                    comparison.relationships.graph_a_count for comparison in comparisons
                ),
                graph_b_count=sum(
                    comparison.relationships.graph_b_count for comparison in comparisons
                ),
                shared_count=sum(
                    comparison.relationships.shared_count for comparison in comparisons
                ),
            ),
        ),
    )


def compare_scene_graphs(
    graph_a: SceneGraph,
    graph_b: SceneGraph,
    *,
    iou_threshold: float = 0.3,
    semantic_threshold: float = 0.6,
    require_spatial_overlap: bool = True,
) -> SceneGraphComparison:
    """Compare standardised graphs using one-to-one object matching.

    Matched endpoints share predicate probability mass. Parallel edges are
    assigned one-to-one to maximise shared mass, without semantic expansion.
    """
    object_matches = match_graphs(
        [graph_a, graph_b], iou_threshold=iou_threshold,
        semantic_threshold=semantic_threshold,
        require_spatial_overlap=require_spatial_overlap,
    )

    # Create a mapping from object UIDs in graph A to their corresponding matched UIDs in graph B.
    object_mapping: dict[UUID, UUID] = {match.obj_a.uid: match.obj_b.uid for match in object_matches}
    graph_b_relationships = {}
    for relationship in graph_b.relationships.values():
        endpoints = (relationship.subject_uid, relationship.object_uid)
        graph_b_relationships.setdefault(endpoints, []).append(relationship)
    graph_a_relationships = {}
    for relationship in graph_a.relationships.values():
        mapped_subject = object_mapping.get(relationship.subject_uid)
        mapped_object = object_mapping.get(relationship.object_uid)
        if mapped_subject is None or mapped_object is None:
            continue
        graph_a_relationships.setdefault((mapped_subject, mapped_object), []).append(relationship)

    shared_scores = []
    for endpoints, relationships in graph_a_relationships.items():
        other = graph_b_relationships.get(endpoints, [])
        if not other:
            continue
        scores = [
            [distribution_overlap(rel.predicates, candidate.predicates) for candidate in other]
            for rel in relationships
        ]
        rows, columns = linear_sum_assignment(scores, maximize=True)
        shared_scores.extend(scores[row][column] for row, column in zip(rows, columns))
    shared_relationships = fsum(shared_scores)

    return SceneGraphComparison(
        objects=ElementComparison(
            graph_a_count=len(graph_a.objects),
            graph_b_count=len(graph_b.objects),
            shared_count=len(object_matches),
        ),
        relationships=ElementComparison(
            graph_a_count=len(graph_a.relationships),
            graph_b_count=len(graph_b.relationships),
            shared_count=shared_relationships,
        ),
    )


def compare_triplet_f1(
    graph_a: SceneGraph, graph_b: SceneGraph, *, soft: bool = False) -> float:
    """Compare directed label triplet multisets, independent of boxes and UUIDs.

    Hard F1 uses the best label/predicate. Soft F1 multiplies candidate
    probabilities (assuming independence) and compares aggregated shared mass.
    Both empty triplet collections score one; one empty collection scores zero.
    """
    counts = []
    for graph in (graph_a, graph_b):
        contributions = {}
        for rel in graph.relationships.values():
            if rel.subject_uid not in graph.objects or rel.object_uid not in graph.objects:
                raise ValueError("Triplet relationship endpoints must belong to the graph.")
            subject = graph.objects[rel.subject_uid]
            object_ = graph.objects[rel.object_uid]
            subjects = subject.labels if soft else {subject.best_label: 1.0}
            predicates = rel.predicates if soft else {rel.best_predicate: 1.0}
            objects = object_.labels if soft else {object_.best_label: 1.0}
            for subject_label, subject_score in subjects.items():
                for predicate, predicate_score in predicates.items():
                    for object_label, object_score in objects.items():
                        key = (subject_label, predicate, object_label)
                        contributions.setdefault(key, []).append(subject_score * predicate_score * object_score)
        counts.append({key: fsum(values) for key, values in contributions.items()})
    a, b = counts
    total = fsum(a.values()) + fsum(b.values())
    shared = fsum(min(score, b.get(key, 0.0)) for key, score in a.items())
    return 1.0 if total == 0 else min(1.0, 2 * shared / total)


def compare_triplet_recall_k(graph_a: SceneGraph, graph_b: SceneGraph, k: int, *, soft: bool = False) -> float:
    """Compute the recall at top-k for directed label triplets."""
    counts = []
    for graph in (graph_a, graph_b):
        contributions = {}
        for rel in graph.relationships.values():
            if rel.subject_uid not in graph.objects or rel.object_uid not in graph.objects:
                raise ValueError("Triplet relationship endpoints must belong to the graph.")
            subject = graph.objects[rel.subject_uid]
            object_ = graph.objects[rel.object_uid]
            subjects = subject.labels if soft else {subject.best_label: 1.0}
            predicates = rel.predicates if soft else {rel.best_predicate: 1.0}
            objects = object_.labels if soft else {object_.best_label: 1.0}
            for subject_label, subject_score in subjects.items():
                for predicate, predicate_score in predicates.items():
                    for object_label, object_score in objects.items():
                        key = (subject_label, predicate, object_label)
                        contributions.setdefault(key, []).append(subject_score * predicate_score * object_score)
        counts.append({key: fsum(values) for key, values in contributions.items()})
    a, b = counts
    top_k_a = sorted(a.items(), key=lambda item: item[1], reverse=True)[:k]
    top_k_keys = {key for key, _ in top_k_a}
    shared = fsum(min(a.get(key, 0.0), b.get(key, 0.0)) for key in top_k_keys)
    total = fsum(a.get(key, 0.0) for key in top_k_keys)
    return 1.0 if total == 0 else min(1.0, shared / total)

def format_comparison_table(comparison: SceneGraphComparison) -> str:
    """Return the comparison as a Markdown table."""
    rows = (
        ("Objects", comparison.objects),
        ("Relationships", comparison.relationships),
        ("Overall", comparison.overall),
    )
    lines = [
        "| Element | Graph A | Graph B | Shared | Only in A | Only in B | Similarity |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(
        "| {name} | {result.graph_a_count} | {result.graph_b_count} | "
        "{result.shared_count:g} | {result.only_in_a:g} | {result.only_in_b:g} | "
        "{result.similarity:.1%} |".format(name=name, result=result)
        for name, result in rows
    )
    return "\n".join(lines)


def compare_paths(
    graph_a_path: Path,
    graph_b_path: Path,
    standardiser: WuPalmerStandardiser,
    *,
    iou_threshold: float = 0.3,
    semantic_threshold: float = 0.6,
    require_spatial_overlap: bool = True,
) -> FolderComparison:
    """Compare a pair of JSON files or all relative-path matches in two folders."""
    pairs, graph_a_only_count, graph_b_only_count = _find_scene_graph_pairs(
        graph_a_path, graph_b_path
    )
    comparisons = []
    for graph_a_file, graph_b_file in tqdm(pairs):
        graph_a = load_scene_graph_json(graph_a_file, source=str(graph_a_file))
        graph_b = load_scene_graph_json(graph_b_file, source=str(graph_b_file))
        for graph in (graph_a, graph_b):
            standardiser.standardise(graph)
        comparisons.append(compare_scene_graphs(
            graph_a, graph_b, iou_threshold=iou_threshold,
            semantic_threshold=semantic_threshold,
            require_spatial_overlap=require_spatial_overlap,
        ))
    return _aggregate_comparisons(
        comparisons, graph_a_only_count, graph_b_only_count
    )


def format_folder_comparison(folder_comparison: FolderComparison) -> str:
    """Return folder-match counts and aggregate graph comparison as Markdown."""
    summary = "\n".join(
        (
            f"Matched scene graphs: {folder_comparison.matched_count}",
            f"Scene graphs only in graph A: {folder_comparison.graph_a_only_count}",
            f"Scene graphs only in graph B: {folder_comparison.graph_b_only_count}",
            f"Scene graphs with differences: {folder_comparison.changed_count}",
        )
    )
    return f"{summary}\n\n{format_comparison_table(folder_comparison.comparison)}"
