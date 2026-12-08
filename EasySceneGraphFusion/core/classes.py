"""Core data models for scene graph fusion.

Provides BoundingBox, SceneObject, Relationship, and SceneGraph — the
common representation that all source formats are converted into before
standardisation and merging.
"""

from __future__ import annotations

import copy

from enum import Enum
import json
import uuid
from dataclasses import dataclass, field
from matplotlib.axes import Axes
import networkx as nx
from numpy import shape
from .labels import normalise_scores




class SceneGraphShape(Enum):
    SPRING = nx.spring_layout
    SPIRAL = nx.spiral_layout
    RANDOM = nx.random_layout
    MULTIPARTITE = nx.multipartite_layout


class SceneGraphJsonEncoder(json.JSONEncoder):
    """JSON encoder that serialises UUID values as strings."""

    def default(self, obj):
        if isinstance(obj, uuid.UUID):
            return str(obj)
        return super().default(obj)
    
@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates.

    Stored as (x_min, y_min, x_max, y_max).
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    # --- constructors ---

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BoundingBox:
        """Create from (x, y, width, height) format."""
        return cls(x, y, x + w, y + h)

    @classmethod
    def from_cxcywh(cls, cx: float, cy: float, w: float, h: float) -> BoundingBox:
        """Create from centre-x, centre-y, width, height."""
        hw, hh = w / 2, h / 2
        return cls(cx - hw, cy - hh, cx + hw, cy + hh)

    # --- geometry helpers ---

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2

    def intersection_area(self, other: BoundingBox) -> float:
        """Area of the intersection rectangle (0 if no overlap)."""
        ix_min = max(self.x_min, other.x_min)
        iy_min = max(self.y_min, other.y_min)
        ix_max = min(self.x_max, other.x_max)
        iy_max = min(self.y_max, other.y_max)
        return max(0.0, ix_max - ix_min) * max(0.0, iy_max - iy_min)

    def iou(self, other: BoundingBox) -> float:
        """Intersection-over-Union with *other*."""
        inter = self.intersection_area(other)
        union = self.area + other.area - inter
        if union <= 0:
            return 0.0
        return inter / union

    def contains(self, other: BoundingBox, threshold: float = 0.9) -> bool:
        """True if *other* is mostly inside *self* (>=threshold of other's area)."""
        if other.area <= 0:
            return False
        return self.intersection_area(other) / other.area >= threshold




@dataclass
class SceneObject:
    """A detected object within a scene graph.

    Attributes:
        label: Candidate probabilities, updated in-place by the Standardiser.
            Legacy strings are accepted and converted to one candidate.
        bbox: Bounding box in pixel coordinates (may be ``None`` for
            sources that don't provide spatial info).
        attributes: Free-form attribute strings (colours, materials, …).
        confidence: Detection confidence from the source model.
        source: Name of the source that produced this object.
        uid: Unique identifier, auto-generated.
        scene_graph_id: Unique identifier of the scene graph this object belongs to. is set when added to a graph
    """
    labels: dict[str, float]
    original_identifier: int = -1
    bbox: BoundingBox | None = None
    attributes: list[str] = field(default_factory=list)
    confidence: float = 1.0
    source: str = ""
    uid: uuid.UUID = field(default_factory=uuid.uuid4)
    scene_graph_id: uuid.UUID|None = None 

    def __setattr__(self, name, value):
        if name == "label":
            value = normalise_scores(value)
        super().__setattr__(name, value)

    @property
    def best_label(self) -> str:
        return min(self.labels, key=lambda label: (-self.labels[label], label))

    def top_k(self, k: int) -> list[tuple[str, float]]:
        """Return the top-k labels sorted by score (descending)."""
        return sorted(self.labels.items(), key=lambda item: (-item[1], item[0]))[:k]

@dataclass
class Relationship:
    """A directed relationship (edge) between two SceneObjects.

    Attributes:
        subject_uid: UID of the subject SceneObject.
        predicate: Candidate probabilities; legacy strings are accepted.
        object_uid: UID of the object SceneObject.
        confidence: Confidence from the source model.
        source: Name of the source that produced this relationship.
        scene_graph_id: Unique identifier of the scene graph this relationship belongs to. is set when added to a graph
        uid: Stable unique identifier, independent of endpoints and predicate.
    """

    subject_uid: uuid.UUID
    predicates: dict[str, float]
    object_uid: uuid.UUID
    confidence: float = 1.0
    source: str = ""
    scene_graph_id: uuid.UUID|None = None 
    uid: uuid.UUID = field(default_factory=uuid.uuid4)

    def __setattr__(self, name, value):
        if name == "predicate":
            value = normalise_scores(value)
        super().__setattr__(name, value)

    @property
    def best_predicate(self) -> str:
        return min(self.predicates, key=lambda predicate: (-self.predicates[predicate], predicate))
    def top_k(self, k: int) -> list[tuple[str, float]]:
        """Return the top-k labels sorted by score (descending)."""
        return sorted(self.predicates.items(), key=lambda item: (-item[1], item[0]))[:k]
    



@dataclass
class SceneGraph:
    """A full scene graph for a single image from one source.

    Attributes:
        image_id: Identifier for the image (e.g. file name, COCO id).
        source: Name of the originating detector / dataset.
        objects: All detected objects.
        relationships: All detected relationships, keyed by their own UUIDs.
    """

    image_id: str
    source: str = ""
    objects: dict[uuid.UUID, SceneObject] = field(default_factory=dict)
    relationships: dict[uuid.UUID, Relationship] = field(default_factory=dict)
    scene_graph_id:uuid.UUID = field(default_factory=uuid.uuid4)

    # --- convenience look-ups ---

    def __post_init__(self):
        for obj in self.objects.values():
            obj.scene_graph_id = self.scene_graph_id
        for rel in self.relationships.values():
            rel.scene_graph_id = self.scene_graph_id

    def object_by_uid(self, uid: str) -> SceneObject | None:
        """Return the object with the given UID, or ``None``."""
        return self.objects.get(uid, None)

    def objects_by_label(self, label: str) -> list[SceneObject]:
        """Return all objects whose current label matches *label*."""
        label = label.strip().lower()
        return [o for o in self.objects.values() if label in o.labels]

    def relationships_for(self, uid: str) -> list[Relationship]:
        """Return all relationships where *uid* is subject or object."""
        return [r for r in self.relationships.values()
                if r.subject_uid == uid or r.object_uid == uid]

    def add_object(self, obj: SceneObject) -> SceneObject:
        """Append an object and return it."""
        obj.scene_graph_id = self.scene_graph_id
        self.objects[obj.uid] = obj
        return obj

    def add_relationship(self, rel: Relationship) -> Relationship:
        """Append a relationship and return it."""
        rel.scene_graph_id = self.scene_graph_id
        self.relationships[rel.uid] = rel
        return rel

    def remove(self, uid: uuid.UUID) -> None:
        """Remove an object and its incident relationships by UID."""
        self.objects.pop(uid, None)
        self.remove_relationships_for(uid)

    
    def remove_relationship(self, uid: uuid.UUID) -> None:
        """Remove one relationship by its own UUID."""
        self.relationships.pop(uid, None)
        
    def remove_relationships_for(self, uid: uuid.UUID) -> None:
        """Remove all relationships incident to the given object UID."""
        self.relationships = {
            rel_uid: rel for rel_uid, rel in self.relationships.items()
            if rel.subject_uid != uid and rel.object_uid != uid
        }
    def remove_relationships_between(
        self, subject_uid: uuid.UUID, object_uid: uuid.UUID, bidirectional: bool = False
    ) -> None:
        """Remove all edges for a directed pair, optionally in both directions."""
        self.relationships = {
            uid: rel for uid, rel in self.relationships.items()
            if not (
                (rel.subject_uid == subject_uid and rel.object_uid == object_uid)
                or (bidirectional and rel.subject_uid == object_uid and rel.object_uid == subject_uid)
            )
        }

    def to_dict(self) -> dict:
        """Return a compact summary of the graph contents."""
        return {
            "image_id": self.image_id,
            "source": self.source,
            "num_objects": len(self.objects),
            "num_relationships": len(self.relationships),
            "labels": sorted({label for o in self.objects.values() for label in o.labels}),
            "predicates": sorted({predicate for r in self.relationships.values() for predicate in r.predicates}),
        }
    def visualise(self,
            node_labels:bool=True,
            edge_labels:bool=True,
            shape:SceneGraphShape=SceneGraphShape.SPRING, # type: ignore
            subsets:dict[str,int]|None=None, # necessary for multipartite layout, ignored otherwise
            axis:Axes|None=None,
            show_plot:bool=True):
        from .visualisation import visualise_graph

        return visualise_graph( self, node_labels=node_labels, edge_labels=edge_labels, shape=shape, subsets=subsets, axis=axis, show_plot=show_plot)

    @classmethod
    def merge(cls, graphs: list[SceneGraph]) -> SceneGraph:
        """Merge multiple scene graphs into one, combining objects and relationships. does not handle conflicts. and does not fuse them together"""
        if not graphs:
            raise ValueError("No graphs to merge")
        merged = cls(image_id=graphs[0].image_id, source="merged")
        for graph in graphs:
            merged.objects |= graph.objects
            merged.relationships |= graph.relationships
        return merged

    def filter_by_confidence(self, threshold: float) -> SceneGraph:
        """Filter objects and relationships based on a confidence threshold."""
        graph = copy.deepcopy(self)
        objects_to_remove = [uid for uid, obj in self.objects.items() if obj.confidence < threshold]
        for uid in objects_to_remove:
            graph.remove(uid)
            
        relationships_to_remove = [uid for uid, rel in self.relationships.items() if rel.confidence < threshold]
        for uid in relationships_to_remove:
            graph.remove_relationship(uid)

        return graph

