"""Blacklist filtering separate from language standardisation."""

from EasySceneGraphFusion.base.classes import SceneGraph


def blacklist_scene_graph(
    graph: SceneGraph,
    blacklist: set[str] | None = None,
    relationship_blacklist: set[str] | None = None,
) -> SceneGraph:
    """Remove blacklisted objects, incident edges, and predicates in-place."""
    labels = {label.strip().lower() for label in (blacklist or ())}
    predicates = {predicate.strip().lower() for predicate in (relationship_blacklist or ())}
    for obj in list(graph.objects.values()):
        if obj.label in labels:
            graph.remove(obj.uid)
    graph.relationships = {
        key: rel for key, rel in graph.relationships.items()
        if rel.predicate not in predicates and rel.canonical_predicate not in predicates
    }
    return graph