"""Shared object scoring and one-to-one matching for comparison and fusion."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from uuid import UUID

from EasySceneGraphFusion.core.classes import Relationship, SceneGraph, SceneObject
from EasySceneGraphFusion.core.labels import distribution_overlap
from EasySceneGraphFusion.fusion.wordnet import WordNetType, wup_confidence


@dataclass
class ObjectMatch:
    """A pair of objects from different sources that were matched."""

    obj_a: SceneObject
    obj_b: SceneObject
    iou: float
    semantic_score: float

    def equals(self, other: ObjectMatch) -> bool:
        """True if this match tracks the same base object as *other*."""
        return self.obj_a.uid == other.obj_a.uid or self.obj_b.uid == other.obj_b.uid

    def confidence(self) -> float:
        """Return a combined confidence score for this match."""
        return self._confidence(self.obj_a, self.obj_b, self.iou, self.semantic_score)

    @staticmethod
    def _confidence(obj1, obj2, iou, semantic_score) -> float:
        """Return a combined confidence score for this match."""
        return sqrt(obj1.confidence * obj2.confidence) * (iou + semantic_score) / 2.0


def _object_key(obj: SceneObject) -> tuple:
    bbox = obj.bbox
    return (
        tuple(sorted(obj.labels.items())),
        () if bbox is None else (bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max),
        tuple(sorted(obj.attributes)), obj.confidence, obj.source, str(obj.uid),
    )


def compute_iou(a: SceneObject, b: SceneObject) -> float:
    if a.bbox is None or b.bbox is None:
        return 0.0
    return a.bbox.iou(b.bbox)


def semantic_similarity(
    a: SceneObject | Relationship,
    b: SceneObject | Relationship,
    word_type=WordNetType.NOUN,
) -> float:
    """Match exact mass first, then score remaining mass using Wu-Palmer."""
    if type(a) != type(b):
        return 0.0
    if isinstance(a, Relationship) and isinstance(b, Relationship):
        la, lb = a.predicates, b.predicates
    elif isinstance(a, SceneObject) and isinstance(b, SceneObject):
        la, lb = a.labels, b.labels
    else:
        return 0.0
    overlap = distribution_overlap(la, lb)
    if overlap == 1.0:
        return overlap
    remaining_a = {label: max(0.0, score - lb.get(label, 0.0)) for label, score in la.items()}
    remaining_b = {label: max(0.0, score - la.get(label, 0.0)) for label, score in lb.items()}
    semantic_mass = fsum(
        score_a * score_b * wup_confidence(label_a, label_b, word_type=word_type)
        for label_a, score_a in remaining_a.items() if score_a > 0
        for label_b, score_b in remaining_b.items() if score_b > 0
    )
    return min(1.0, overlap + semantic_mass / (1.0 - overlap))


def score_object_pair(
    a: SceneObject,
    b: SceneObject,
    *,
    iou_threshold: float = 0.3,
    semantic_threshold: float = 0.6,
    require_spatial_overlap: bool = True,
) -> ObjectMatch | None:
    """Score a pair, rejecting it if spatial or semantic thresholds are missed."""
    iou = compute_iou(a, b)
    sem = semantic_similarity(a, b)
    spatial_ok = (
        not require_spatial_overlap
        or iou >= iou_threshold
        or a.bbox is None
        or b.bbox is None
    )
    if spatial_ok and sem >= semantic_threshold:
        return ObjectMatch(a, b, iou, sem)
    return None


def match_objects(
    base_objects: list[SceneObject],
    incoming_objects: list[SceneObject],
    *,
    iou_threshold: float = 0.3,
    semantic_threshold: float = 0.6,
    require_spatial_overlap: bool = True,
) -> tuple[list[ObjectMatch], list[SceneObject]]:
    """Return greedy best-first matches and unmatched incoming objects."""
    candidates: list[ObjectMatch] = []
    for incoming in incoming_objects:
        for base in base_objects:
            candidate = score_object_pair(
                base, incoming, iou_threshold=iou_threshold,
                semantic_threshold=semantic_threshold,
                require_spatial_overlap=require_spatial_overlap,
            )
            if candidate is not None:
                candidates.append(candidate)

    candidates.sort(key=lambda candidate: (
        candidate.confidence(), _object_key(candidate.obj_a), _object_key(candidate.obj_b),
    ), reverse=True)
    used_base: set[UUID] = set()
    used_incoming: set[UUID] = set()
    matches: list[ObjectMatch] = []
    for candidate in candidates:
        if candidate.obj_a.uid in used_base or candidate.obj_b.uid in used_incoming:
            continue
        matches.append(candidate)
        used_base.add(candidate.obj_a.uid)
        used_incoming.add(candidate.obj_b.uid)

    unmatched = [obj for obj in incoming_objects if obj.uid not in used_incoming]
    return matches, unmatched


def match_graphs(
    graphs: list[SceneGraph],
    *,
    iou_threshold: float = 0.3,
    semantic_threshold: float = 0.6,
    require_spatial_overlap: bool = True,
) -> list[ObjectMatch]:
    """Match each pair of graphs independently without merging their contents."""
    all_matches: list[ObjectMatch] = []
    for i in range(len(graphs) - 1):
        for j in range(i + 1, len(graphs)):
            matches, _ = match_objects(
                list(graphs[i].objects.values()), list(graphs[j].objects.values()),
                iou_threshold=iou_threshold, semantic_threshold=semantic_threshold,
                require_spatial_overlap=require_spatial_overlap,
            )
            all_matches.extend(matches)
    return all_matches
