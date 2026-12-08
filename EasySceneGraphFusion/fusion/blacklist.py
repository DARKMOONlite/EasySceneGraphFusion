"""Blacklist filtering separate from language standardisation."""

from EasySceneGraphFusion.core.classes import SceneGraph

#TODO review if this is the best process
def blacklist_scene_graph(
    graph: SceneGraph,
    blacklist: set[str] | None = None,
    relationship_blacklist: set[str] | None = None,
) -> SceneGraph:
    """Remove candidates, deleting objects or edges only when none remain."""
    labels = {label.strip().lower() for label in (blacklist or ())}
    predicates = {predicate.strip().lower() for predicate in (relationship_blacklist or ())}
    for obj in list(graph.objects.values()):
        retained = {label: score for label, score in obj.labels.items() if label not in labels}
        if retained:
            obj.labels = retained
        else:
            graph.remove(obj.uid)
    for rel in list(graph.relationships.values()):
        retained = {predicate: score for predicate, score in rel.predicates.items() if predicate not in predicates}
        if retained:
            rel.predicates = retained
        else:
            graph.remove_relationship(rel.uid)
    return graph