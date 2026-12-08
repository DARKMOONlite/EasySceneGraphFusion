from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import sys
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from EasySceneGraphFusion.core.classes import BoundingBox, Relationship, SceneGraph, SceneObject
from EasySceneGraphFusion.core.io import load_scene_graph_json, save_scene_graph_json, scene_graph_to_dict
from EasySceneGraphFusion.fusion import compare_triplet_f1
from EasySceneGraphFusion.fusion.comparison import compare_scene_graphs
from EasySceneGraphFusion.fusion.fusion import FusionConfig, SceneGraphFusion
from EasySceneGraphFusion.fusion.matching import match_objects, semantic_similarity


class TopKTests(unittest.TestCase):
    def setUp(self):
        self.wup = self.enterContext(patch(
            "EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=0.0,
        ))

    def graph(self, label="dog", predicate="on", object_label="car", confidence=1.0):
        graph = SceneGraph("frame")
        subject = graph.add_object(SceneObject(
            label, bbox=BoundingBox(0, 0, 10, 10), confidence=confidence,
        ))
        object_ = graph.add_object(SceneObject(
            object_label, bbox=BoundingBox(20, 0, 30, 10), confidence=confidence,
        ))
        graph.add_relationship(Relationship(subject.uid, predicate, object_.uid, confidence=confidence))
        return graph

    def test_similarity_uses_exact_mass_and_semantic_residual_without_exceeding_one(self):
        a = SceneObject({"dog": 0.8, "wolf": 0.2})
        b = SceneObject({"dog": 0.6, "cat": 0.4})
        self.assertAlmostEqual(semantic_similarity(a, b), 0.6)
        self.wup.return_value = 0.5
        self.assertAlmostEqual(semantic_similarity(a, b), 0.8)
        self.assertAlmostEqual(semantic_similarity(b, a), 0.8)
        self.wup.return_value = 1.0
        self.assertAlmostEqual(semantic_similarity(a, b), 1.0)
        self.assertEqual(semantic_similarity(a, deepcopy(a)), 1.0)
        self.assertEqual(semantic_similarity(SceneObject("dog"), SceneObject("hound")), 1.0)
        self.assertEqual(semantic_similarity(a, Relationship(uuid4(), "dog", uuid4())), 0.0)

    def test_topk_fusion_averages_entire_groups_deterministically_and_preserves_inputs(self):
        graphs = [
            self.graph({"dog": 0.9, "wolf": 0.1}, {"on": 0.9, "above": 0.1}, confidence=0.9),
            self.graph({"dog": 0.6, "wolf": 0.4}, {"on": 0.6, "above": 0.4}, confidence=0.3),
            self.graph({"dog": 0.7, "cat": 0.3}, {"on": 0.7, "near": 0.3}, confidence=0.6),
        ]
        before = deepcopy(graphs)
        fusion = SceneGraphFusion(FusionConfig(relationship_semantic_threshold=0.6))
        expected_label = {"dog": 0.7833333333333333, "wolf": 0.11666666666666667, "cat": 0.1}
        for ordered in permutations(graphs):
            merged = fusion.merge_scene_graphs(list(ordered))
            self.assertEqual(len(merged.objects), 2)
            self.assertEqual(len(merged.relationships), 1)
            dog = merged.objects_by_label("dog")[0]
            for label, score in expected_label.items():
                self.assertAlmostEqual(dog.labels[label], score)
            rel = next(iter(merged.relationships.values()))
            self.assertAlmostEqual(rel.predicates["on"], expected_label["dog"])
            self.assertAlmostEqual(rel.predicates["above"], expected_label["wolf"])
            self.assertAlmostEqual(rel.predicates["near"], expected_label["cat"])
        self.assertEqual(graphs, before)

    def test_zero_confidence_fusion_uses_equal_weights(self):
        graphs = [
            self.graph({"dog": 0.8, "wolf": 0.2}, confidence=0),
            self.graph({"dog": 0.6, "wolf": 0.4}, confidence=0),
        ]
        merged = SceneGraphFusion().merge_scene_graphs(graphs)
        self.assertAlmostEqual(merged.objects_by_label("dog")[0].labels["dog"], 0.7)

    def test_equal_score_matches_and_fusion_ignore_input_iteration_order(self):
        a = self.graph({"dog": 0.8, "wolf": 0.2})
        b = self.graph({"dog": 0.8, "wolf": 0.2})
        for graph in (a, b):
            dog = graph.objects_by_label("dog")[0]
            graph.add_object(SceneObject(dog.labels, bbox=dog.bbox))
        fusion = SceneGraphFusion()
        expected = scene_graph_to_dict(fusion.merge_scene_graphs([a, b]))
        objects_a, objects_b = list(a.objects.values()), list(b.objects.values())
        matches, _ = match_objects(objects_a, objects_b)
        pairs = {(match.obj_a.uid, match.obj_b.uid) for match in matches}
        reordered, _ = match_objects(objects_a[::-1], objects_b[::-1])
        self.assertEqual({(match.obj_a.uid, match.obj_b.uid) for match in reordered}, pairs)
        a.objects = dict(reversed(list(a.objects.items())))
        b.objects = dict(reversed(list(b.objects.items())))
        self.assertEqual(scene_graph_to_dict(fusion.merge_scene_graphs([b, a])), expected)

    def test_relationship_exact_mode_requires_equal_distributions(self):
        first = self.graph(predicate={"on": 0.8, "above": 0.2})
        second = self.graph(predicate={"on": 0.7, "above": 0.3})
        fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode="exact"))
        self.assertEqual(len(fusion.merge_scene_graphs([first, second]).relationships), 2)
        next(iter(second.relationships.values())).predicates = {"above": 2, "on": 8}
        self.assertEqual(len(fusion.merge_scene_graphs([first, second]).relationships), 1)

    def test_partial_relationship_comparison_is_one_to_one_and_directed(self):
        a = self.graph(predicate={"on": 0.6, "above": 0.4})
        b = self.graph(predicate="on")
        rel = next(iter(a.relationships.values()))
        a.add_relationship(Relationship(rel.subject_uid, rel.predicates, rel.object_uid))
        comparison = compare_scene_graphs(a, b)
        self.assertAlmostEqual(comparison.relationships.shared_count, 0.6)
        self.assertAlmostEqual(comparison.relationships.similarity, 0.4)
        self.assertTrue(comparison.has_differences)
        reverse = next(iter(b.relationships.values()))
        reverse.subject_uid, reverse.object_uid = reverse.object_uid, reverse.subject_uid
        self.assertEqual(compare_scene_graphs(a, b).relationships.shared_count, 0)

    def test_parallel_edge_assignment_maximises_total_overlap(self):
        a = self.graph(predicate={"on": 0.6, "above": 0.4})
        b = self.graph(predicate="on")
        for graph, predicate in ((a, "on"), (b, "above")):
            rel = next(iter(graph.relationships.values()))
            graph.add_relationship(Relationship(rel.subject_uid, predicate, rel.object_uid))
        self.assertAlmostEqual(compare_scene_graphs(a, b).relationships.shared_count, 1.4)

    def test_hard_and_soft_triplet_f1_include_all_three_distributions(self):
        a = self.graph({"dog": 0.8, "wolf": 0.2}, {"on": 0.7, "above": 0.3}, {"car": 0.6, "truck": 0.4})
        b = self.graph()
        self.assertEqual(compare_triplet_f1(a, b), 1.0)
        self.assertAlmostEqual(compare_triplet_f1(a, b, soft=True), 0.8 * 0.7 * 0.6)
        self.assertAlmostEqual(compare_triplet_f1(b, a, soft=True), 0.8 * 0.7 * 0.6)
        self.assertAlmostEqual(compare_triplet_f1(a, deepcopy(a), soft=True), 1.0)
        rel = next(iter(b.relationships.values()))
        rel.subject_uid, rel.object_uid = rel.object_uid, rel.subject_uid
        self.assertEqual(compare_triplet_f1(a, b, soft=True), 0.0)

    def test_triplet_f1_preserves_duplicates_and_handles_empty_and_invalid_graphs(self):
        a, b = self.graph(), self.graph()
        rel = next(iter(a.relationships.values()))
        a.add_relationship(Relationship(rel.subject_uid, rel.predicates, rel.object_uid))
        for soft in (False, True):
            self.assertAlmostEqual(compare_triplet_f1(a, b, soft=soft), 2 / 3)
            self.assertEqual(compare_triplet_f1(a, SceneGraph("empty"), soft=soft), 0)
            self.assertEqual(compare_triplet_f1(SceneGraph("a"), SceneGraph("b"), soft=soft), 1)
        rel.object_uid = uuid4()
        with self.assertRaisesRegex(ValueError, "endpoints"):
            compare_triplet_f1(a, b)

    def test_topk_json_roundtrip_and_candidate_lookup(self):
        graph = self.graph({
            "dog": 0.8444218515250481, "wolf": 0.7579544029403025,
            "cat": 0.420571580830845, "fox": 0.25891675029296335,
            "bear": 0.5112747213686085,
        }, {"on": 0.7, "above": 0.3})
        subject = graph.objects_by_label("wolf")[0]
        self.assertEqual(subject.best_label, "dog")
        self.assertEqual(graph.to_dict()["predicates"], ["above", "on"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            save_scene_graph_json(graph, path)
            loaded = load_scene_graph_json(path)
        self.assertEqual(scene_graph_to_dict(loaded), scene_graph_to_dict(graph))

    def test_temporal_compression_preserves_candidates_and_hashes_predicate_scores(self):
        base_tracker = ModuleType("boxmot.trackers.basetracker")
        base_tracker.BaseTracker = Mock
        tracker_zoo = ModuleType("boxmot.trackers.tracker_zoo")
        tracker_zoo.create_tracker = Mock()
        with patch.dict(sys.modules, {
            "boxmot.trackers.basetracker": base_tracker,
            "boxmot.trackers.tracker_zoo": tracker_zoo,
        }):
            from EasySceneGraphFusion.temporal.graph import TemporalSceneGraph

        a = self.graph({"dog": 0.9, "wolf": 0.1}, {"on": 0.8, "above": 0.2}, confidence=0.9)
        b = self.graph({"dog": 0.6, "wolf": 0.4}, {"on": 0.8, "above": 0.2}, confidence=0.3)
        before = deepcopy([a, b])
        temporal = TemporalSceneGraph([a, b])
        for label in ("dog", "car"):
            temporal.add_link([a.objects_by_label(label)[0], b.objects_by_label(label)[0]], [a, b])
        compressed = temporal.compress()
        self.assertEqual(len(compressed.objects), 2)
        self.assertEqual(len(compressed.relationships), 1)
        self.assertAlmostEqual(compressed.objects_by_label("wolf")[0].labels["dog"], 0.825)
        self.assertEqual([a, b], before)
