from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from EasySceneGraphFusion.core.classes import BoundingBox, Relationship, SceneGraph, SceneObject
from EasySceneGraphFusion.fusion.fusion import FusionConfig, SceneGraphFusion
from EasySceneGraphFusion.fusion.matching import match_graphs, match_objects
from EasySceneGraphFusion.fusion.wordnet import WuPalmerStandardiser


class SceneGraphFusionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=0.0))

    def make_graph(self, number, *, offset=0, confidence=0.8, predicate="on"):
        source = f"source-{number}"
        graph = SceneGraph("frame", source=source)
        person = graph.add_object(SceneObject(
            "person", bbox=BoundingBox(offset, 0, offset + 10, 10),
            confidence=confidence, source=source, attributes=["visible", source],
        ))
        car = graph.add_object(SceneObject(
            "car", bbox=BoundingBox(offset + 20, 0, offset + 30, 10),
            confidence=confidence, source=source,
        ))
        graph.add_relationship(Relationship(
            person.uid, predicate, car.uid, confidence=confidence, source=source,
        ))
        return graph

    def test_empty_and_single_graph_inputs(self):
        fusion = SceneGraphFusion()
        self.assertEqual(fusion.match([]), [])
        self.assertFalse(fusion.merge_scene_graphs([]).objects)
        self.assertFalse(fusion.merge_scene_graphs([]).relationships)
        graph = self.make_graph(1)
        self.assertEqual(fusion.match([graph]), [])
        self.assertEqual(len(fusion.merge_scene_graphs([graph]).objects), 2)

    def test_matching_obeys_spatial_and_semantic_thresholds(self):
        cases = (
            ("same box and label", "dog", BoundingBox(0, 0, 10, 10), True, 0.6, 1),
            ("partial overlap above threshold", "dog", BoundingBox(5, 0, 15, 10), True, 0.6, 1),
            ("partial overlap below threshold", "dog", BoundingBox(6, 0, 16, 10), True, 0.6, 0),
            ("no overlap", "dog", BoundingBox(20, 0, 30, 10), True, 0.6, 0),
            ("overlap disabled", "dog", BoundingBox(20, 0, 30, 10), False, 0.6, 1),
            ("missing box", "dog", None, True, 0.6, 1),
            ("semantic threshold met", "hound", BoundingBox(0, 0, 10, 10), True, 0.7, 1),
            ("semantic threshold missed", "hound", BoundingBox(0, 0, 10, 10), True, 0.71, 0),
        )
        for name, label, bbox, require_overlap, semantic_threshold, expected in cases:
            with self.subTest(name=name):
                first, second = SceneGraph("frame"), SceneGraph("frame")
                first.add_object(SceneObject("dog", bbox=BoundingBox(0, 0, 10, 10)))
                second.add_object(SceneObject(label, bbox=bbox))
                fusion = SceneGraphFusion(FusionConfig(
                    require_spatial_overlap=require_overlap, semantic_threshold=semantic_threshold,
                ))
                with patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=0.7):
                    self.assertEqual(len(match_graphs(
                        [first, second], require_spatial_overlap=require_overlap,
                        semantic_threshold=semantic_threshold,
                    )), expected)
                    self.assertEqual(len(fusion.match([first, second])), expected)
                    self.assertEqual(
                        len(fusion.merge_scene_graphs([first, second]).objects), 2 - expected
                    )

    def test_greedy_matching_is_one_to_one_and_prefers_higher_confidence(self):
        first, second = self.make_graph(1), self.make_graph(2)
        preferred = first.objects_by_label("person")[0]
        rejected = first.add_object(SceneObject("person", bbox=preferred.bbox, confidence=0.1))

        matches = SceneGraphFusion().match([first, second])

        self.assertEqual(len(matches), 2)
        self.assertEqual(len({match.obj_a.uid for match in matches}), 2)
        self.assertEqual(len({match.obj_b.uid for match in matches}), 2)
        person_match = next(match for match in matches if match.obj_b.best_label == "person")
        self.assertIs(person_match.obj_a, preferred)
        direct_matches, unmatched = match_objects(
            list(second.objects.values()), list(first.objects.values())
        )
        self.assertEqual(len(direct_matches), 2)
        self.assertEqual(unmatched, [rejected])

    def test_shared_matching_preserves_empty_and_multigraph_pairwise_results(self):
        graphs = [self.make_graph(number) for number in range(3)]
        self.assertEqual(match_graphs([]), [])
        self.assertEqual(match_graphs(graphs[:1]), [])

        matches = match_graphs(graphs)

        self.assertEqual(len(matches), 6)
        self.assertEqual(
            {(match.obj_a.scene_graph_id, match.obj_b.scene_graph_id) for match in matches},
            {
                (graphs[0].scene_graph_id, graphs[1].scene_graph_id),
                (graphs[0].scene_graph_id, graphs[2].scene_graph_id),
                (graphs[1].scene_graph_id, graphs[2].scene_graph_id),
            },
        )
        self.assertEqual(matches, SceneGraphFusion().match(graphs))

    def test_fusion_merges_metadata_remaps_edges_and_leaves_inputs_unchanged(self):
        graphs = [
            self.make_graph(2, offset=2, confidence=0.6),
            self.make_graph(1, confidence=0.9),
        ]
        before = deepcopy(graphs)

        merged = SceneGraphFusion().merge_scene_graphs(graphs)

        self.assertEqual(len(merged.objects), 2)
        self.assertEqual(merged.source, "source-1+source-2")
        for label, x_min in (("person", 1), ("car", 21)):
            obj = merged.objects_by_label(label)[0]
            self.assertEqual(obj.bbox, BoundingBox(x_min, 0, x_min + 10, 10))
            self.assertEqual(obj.confidence, 0.9)
            self.assertEqual(obj.source, merged.source)
            self.assertEqual(obj.uid, min(
                (graph.objects_by_label(label)[0].uid for graph in graphs), key=str,
            ))
            self.assertEqual(obj.scene_graph_id, merged.scene_graph_id)
        person = merged.objects_by_label("person")[0]
        car = merged.objects_by_label("car")[0]
        self.assertEqual(person.attributes, ["source-1", "source-2", "visible"])
        relationship_uid = next(iter(graphs[1].relationships))
        self.assertEqual(list(merged.relationships), [relationship_uid])
        relationship = merged.relationships[relationship_uid]
        self.assertEqual((relationship.subject_uid, relationship.object_uid), (person.uid, car.uid))
        self.assertEqual(relationship.source, merged.source)
        self.assertEqual(relationship.confidence, 0.9)
        self.assertEqual(relationship.scene_graph_id, merged.scene_graph_id)
        self.assertEqual(graphs, before)

    def test_inverse_confidence_combines_independent_evidence(self):
        graphs = [self.make_graph(1, confidence=0.6), self.make_graph(2, confidence=0.9)]

        merged = SceneGraphFusion(FusionConfig(inverse_confidence_calculation=True)).merge_scene_graphs(graphs)

        for item in (*merged.objects.values(), *merged.relationships.values()):
            self.assertAlmostEqual(item.confidence, 0.96)

    def test_object_groups_never_contain_two_detections_from_one_graph(self):
        graphs = [self.make_graph(number) for number in range(3)]
        person = graphs[0].objects_by_label("person")[0]
        graphs[0].add_object(SceneObject("person", bbox=person.bbox, confidence=0.1))

        merged = SceneGraphFusion().merge_scene_graphs(graphs)

        self.assertEqual(len(merged.objects), 3)
        self.assertEqual(len(merged.objects_by_label("person")), 2)

    def test_fusion_values_do_not_depend_on_input_graph_order(self):
        graphs = [
            self.make_graph(1, confidence=0.6),
            self.make_graph(2, offset=1, confidence=0.8),
            self.make_graph(3, offset=2, confidence=0.9),
        ]
        fusion = SceneGraphFusion()
        expected = fusion.merge_scene_graphs(graphs)
        for ordered in permutations(graphs):
            with self.subTest(order=[graph.source for graph in ordered]):
                actual = fusion.merge_scene_graphs(list(ordered))
                self.assertEqual(actual.source, expected.source)
                self.assertEqual(
                    {uid: replace(obj, scene_graph_id=None) for uid, obj in actual.objects.items()},
                    {uid: replace(obj, scene_graph_id=None) for uid, obj in expected.objects.items()},
                )
                self.assertEqual(
                    {key: replace(rel, scene_graph_id=None) for key, rel in actual.relationships.items()},
                    {key: replace(rel, scene_graph_id=None) for key, rel in expected.relationships.items()},
                )

    def test_strict_standardisation_before_fusion_removes_incident_relationships(self):
        graph = self.make_graph(1)
        nlp = lambda text: [SimpleNamespace(lemma_=word) for word in text.split()]
        with (
            patch("EasySceneGraphFusion.fusion.standardiser.spacy.load", return_value=nlp),
            patch("EasySceneGraphFusion.fusion.wordnet.wup_confidence", return_value=0.0),
        ):
            standardiser = WuPalmerStandardiser()
            standardiser.set_vocabulary({"person"}, {"on"}, strict=True)
            standardised = standardiser.standardise(deepcopy(graph))

        merged = SceneGraphFusion().merge_scene_graphs([standardised])

        self.assertEqual([obj.best_label for obj in merged.objects.values()], ["person"])
        self.assertFalse(merged.relationships)
        self.assertEqual(len(graph.objects), 2)
        self.assertEqual(len(graph.relationships), 1)

    def test_exact_relationship_merging_uses_updated_predicates(self):
        first = self.make_graph(1, predicate="above", confidence=0.6)
        second = self.make_graph(2, confidence=0.9)
        next(iter(first.relationships.values())).predicates = "on"

        merged = SceneGraphFusion(FusionConfig(relationship_merge_mode="exact")).merge_scene_graphs(
            [first, second]
        )

        self.assertEqual(len(merged.relationships), 1)
        relationship = next(iter(merged.relationships.values()))
        self.assertEqual(relationship.predicates, {"on": 1.0})
        self.assertEqual(relationship.source, "source-1+source-2")
        self.assertEqual(relationship.uid, next(iter(second.relationships)))

    def test_semantically_similar_relationships_merge_above_threshold(self):
        graphs = [
            self.make_graph(1, predicate="above", confidence=0.6),
            self.make_graph(2, confidence=0.9),
        ]
        for similarity, expected_count in ((0.79, 2), (0.8, 1)):
            with self.subTest(similarity=similarity):
                fusion = SceneGraphFusion(FusionConfig(
                    relationship_merge_mode="wupalmer", relationship_semantic_threshold=0.8,
                ))
                with patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=similarity):
                    merged = fusion.merge_scene_graphs(graphs)

                self.assertEqual(len(merged.relationships), expected_count)
                if expected_count == 1:
                    self.assertEqual(next(iter(merged.relationships.values())).source, "source-1+source-2")

    def test_single_edge_mode_keeps_the_highest_confidence_relationship(self):
        graphs = [
            self.make_graph(1, predicate="above", confidence=0.9),
            self.make_graph(2, confidence=0.6),
        ]
        for mode in ("none", "exact", "wupalmer"):
            with self.subTest(mode=mode):
                fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode=mode, multi_graph=False))
                merged = fusion.merge_scene_graphs(graphs)

                self.assertEqual(len(merged.relationships), 1)
                self.assertEqual(next(iter(merged.relationships.values())).best_predicate, "above")

    def test_single_edge_mode_selects_after_combining_relationship_confidences(self):
        graphs = [
            self.make_graph(1, predicate="above", confidence=0.6),
            self.make_graph(2, predicate="above", confidence=0.6),
            self.make_graph(3, predicate="on", confidence=0.8),
        ]
        fusion = SceneGraphFusion(FusionConfig(
            relationship_merge_mode="exact", multi_graph=False, inverse_confidence_calculation=True,
        ))

        merged = fusion.merge_scene_graphs(graphs)

        self.assertEqual(len(merged.relationships), 1)
        relationship = next(iter(merged.relationships.values()))
        self.assertEqual(relationship.predicates, {"above": 1.0})
        self.assertAlmostEqual(relationship.confidence, 0.84)

    def test_multigraph_fusion_preserves_distinct_relationships(self):
        graphs = [self.make_graph(1, predicate="above"), self.make_graph(2, predicate="on")]
        for mode in ("none", "exact", "wupalmer"):
            with self.subTest(mode=mode):
                fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode=mode, multi_graph=True))
                merged = fusion.merge_scene_graphs(graphs)

                self.assertEqual(len(merged.relationships), 2)
                self.assertEqual({rel.best_predicate for rel in merged.relationships.values()}, {"above", "on"})

    def test_no_merging_preserves_relationship_ids_even_for_identical_predicates(self):
        graphs = [self.make_graph(1, confidence=0.1), self.make_graph(2)]
        before = deepcopy(graphs)
        fusion = SceneGraphFusion(FusionConfig(
            relationship_merge_mode="none", inverse_confidence_calculation=True,
        ))

        merged = fusion.merge_scene_graphs(graphs)

        self.assertEqual(set(merged.relationships), {
            uid for graph in graphs for uid in graph.relationships
        })
        self.assertEqual(len(merged.relationships), 2)
        for graph in graphs:
            for uid, relationship in graph.relationships.items():
                actual = merged.relationships[uid]
                self.assertEqual(actual.predicates, relationship.predicates)
                self.assertEqual(actual.confidence, relationship.confidence)
                self.assertEqual(actual.source, relationship.source)
        self.assertEqual(graphs, before)

    def test_grouping_modes_differ_on_same_input_duplicates(self):
        graph = self.make_graph(1)
        relationship = next(iter(graph.relationships.values()))
        graph.add_relationship(replace(relationship, uid=uuid4()))
        before = deepcopy(graph)

        for mode, expected_count in (("none", 2), ("exact", 1), ("wupalmer", 2)):
            with self.subTest(mode=mode):
                fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode=mode))
                merged = fusion.merge_scene_graphs([graph])

                self.assertEqual(len(merged.relationships), expected_count)
                self.assertEqual(graph, before)

    def test_wupalmer_grouping_does_not_indirectly_merge_same_input_edges(self):
        first = self.make_graph(1, predicate="above", confidence=0.6)
        second = self.make_graph(2, predicate="on", confidence=0.9)
        original = next(iter(first.relationships.values()))
        first.add_relationship(Relationship(
            original.subject_uid, "over", original.object_uid,
            confidence=0.7, source=first.source,
        ))
        fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode="wupalmer"))

        with patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=1.0):
            merged = fusion.merge_scene_graphs([first, second])

        self.assertEqual(len(merged.relationships), 2)
        self.assertCountEqual(
            [rel.source for rel in merged.relationships.values()], ["source-1", "source-1+source-2"]
        )

    def test_unknown_relationship_merge_mode_is_rejected(self):
        fusion = SceneGraphFusion(FusionConfig(relationship_merge_mode="wu-palmer"))

        with self.assertRaisesRegex(ValueError, "Unknown relationship merge mode.*wu-palmer"):
            fusion.merge_scene_graphs([self.make_graph(1)])

if __name__ == "__main__":
    unittest.main()