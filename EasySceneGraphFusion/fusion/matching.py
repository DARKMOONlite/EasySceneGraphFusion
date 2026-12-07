"""Shared object scoring and one-to-one matching for comparison and fusion."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from uuid import UUID

from EasySceneGraphFusion.core.classes import Relationship, SceneGraph, SceneObject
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


def compute_iou(a: SceneObject, b: SceneObject) -> float:
    if a.bbox is None or b.bbox is None:
        return 0.0
    return a.bbox.iou(b.bbox)


def semantic_similarity(
    a: SceneObject | Relationship,
    b: SceneObject | Relationship,
    word_type=WordNetType.NOUN,
) -> float:
    """Return 1.0 for identical labels or predicates, else use Wu-Palmer."""
    if type(a) != type(b):
        return 0.0
    if isinstance(a, Relationship) and isinstance(b, Relationship):
        la, lb = a.predicate, b.predicate
    elif isinstance(a, SceneObject) and isinstance(b, SceneObject):
        la, lb = a.label, b.label
    else:
        return 0.0
    if la == lb:
        return 1.0
    return wup_confidence(la, lb, word_type=word_type)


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

    candidates.sort(key=lambda candidate: candidate.confidence(), reverse=True)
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
