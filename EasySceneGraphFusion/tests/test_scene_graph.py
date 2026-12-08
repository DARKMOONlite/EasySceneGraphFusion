import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

import matplotlib.pyplot as plt

from EasySceneGraphFusion.core.classes import Relationship, SceneGraph, SceneGraphShape, SceneObject
from EasySceneGraphFusion.core.io import load_scene_graph_json, save_scene_graph_json, scene_graph_to_dict
from EasySceneGraphFusion.core.visualisation import visualise_graph


class SceneGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = SceneGraph("frame", source="detector")
        self.dog = self.graph.add_object(SceneObject("dog", confidence=0.9))
        self.cat = self.graph.add_object(SceneObject("cat", confidence=0.8))
        self.other_dog = self.graph.add_object(SceneObject("dog", confidence=0.2))
        self.forward = self.graph.add_relationship(
            Relationship(self.dog.uid, "near", self.cat.uid, confidence=0.8)
        )
        self.reverse = self.graph.add_relationship(
            Relationship(self.cat.uid, "above", self.dog.uid, confidence=0.7)
        )
        self.unrelated = self.graph.add_relationship(
            Relationship(self.cat.uid, "near", self.other_dog.uid, confidence=0.9)
        )

    def test_constructor_and_additions_assign_graph_ownership(self):
        for item in (*self.graph.objects.values(), *self.graph.relationships.values()):
            self.assertEqual(item.scene_graph_id, self.graph.scene_graph_id)
        graph = SceneGraph(
            "other-frame",
            objects={self.dog.uid: self.dog, self.cat.uid: self.cat},
            relationships={self.forward.uid: self.forward},
        )

        self.assertEqual(self.dog.scene_graph_id, graph.scene_graph_id)
        self.assertEqual(self.forward.scene_graph_id, graph.scene_graph_id)

    def test_relationship_uuids_preserve_parallel_edges_with_identical_predicates(self):
        duplicate = self.graph.add_relationship(
            Relationship(self.dog.uid, "near", self.cat.uid)
        )

        self.assertEqual(len(self.graph.relationships), 4)
        self.assertIs(self.graph.relationships[self.forward.uid], self.forward)
        self.assertIs(self.graph.relationships[duplicate.uid], duplicate)

    def test_parallel_edges_survive_json_round_trip_without_changing_the_schema(self):
        self.graph.add_relationship(Relationship(self.dog.uid, "above", self.cat.uid))
        self.graph.add_relationship(Relationship(self.dog.uid, "near", self.cat.uid))
        expected = scene_graph_to_dict(self.graph)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "graph.json"
            save_scene_graph_json(self.graph, path)
            loaded = load_scene_graph_json(path)

        self.assertEqual(len(loaded.relationships), 5)
        self.assertEqual(scene_graph_to_dict(loaded), expected)
        for uid, rel in loaded.relationships.items():
            self.assertEqual(uid, rel.uid)
            self.assertEqual(rel.scene_graph_id, loaded.scene_graph_id)

    def test_lookups_use_current_labels_and_both_relationship_directions(self):
        self.assertIs(self.graph.object_by_uid(self.dog.uid), self.dog)
        self.assertIsNone(self.graph.object_by_uid(uuid4()))
        self.assertEqual(self.graph.objects_by_label("DOG"), [self.dog, self.other_dog])
        self.dog.labels = "hound"
        self.assertEqual(self.graph.objects_by_label("dog"), [self.other_dog])
        self.assertEqual(self.graph.relationships_for(self.dog.uid), [self.forward, self.reverse])
        self.assertEqual(self.graph.relationships_for(uuid4()), [])

    def test_removing_object_removes_incoming_and_outgoing_edges_only(self):
        self.graph.remove(self.dog.uid)
        self.graph.remove(uuid4())

        self.assertEqual(set(self.graph.objects), {self.cat.uid, self.other_dog.uid})
        self.assertEqual(list(self.graph.relationships.values()), [self.unrelated])

    def test_removing_relationship_between_two_objects_keeps_unrelated_edges(self):
        self.graph.add_relationship(Relationship(self.dog.uid, "above", self.cat.uid))
        self.graph.remove_relationships_between(self.dog.uid, self.cat.uid, bidirectional=True)

        self.assertEqual(list(self.graph.relationships.values()), [self.unrelated])
        self.assertEqual(len(self.graph.objects), 3)

    def test_removing_relationship_by_uuid_keeps_parallel_and_reverse_edges(self):
        parallel = self.graph.add_relationship(Relationship(self.dog.uid, "above", self.cat.uid))

        self.graph.remove_relationship(self.forward.uid)
        self.graph.remove_relationship(uuid4())

        self.assertNotIn(self.forward.uid, self.graph.relationships)
        self.assertIs(self.graph.relationships[parallel.uid], parallel)
        self.assertIs(self.graph.relationships[self.reverse.uid], self.reverse)
        self.assertIs(self.graph.relationships[self.unrelated.uid], self.unrelated)

    def test_removing_multiple_relationships_with_object_uuid(self):
        parallel = self.graph.add_relationship(Relationship(self.dog.uid, "above", self.cat.uid))
        self.graph.remove(self.dog.uid)

        self.assertNotIn(self.forward.uid, self.graph.relationships)
        self.assertNotIn(self.reverse.uid, self.graph.relationships)
        self.assertNotIn(parallel.uid, self.graph.relationships)
        self.assertIn(self.unrelated.uid, self.graph.relationships)

    def test_removing_relationships_by_endpoints_keeps_reverse_edges(self):
        parallel = self.graph.add_relationship(Relationship(self.dog.uid, "above", self.cat.uid))
        self.graph.remove_relationships_between(self.dog.uid, self.cat.uid)

        self.assertNotIn(self.forward.uid, self.graph.relationships)
        self.assertNotIn(parallel.uid, self.graph.relationships)
        self.assertIs(self.graph.relationships[self.reverse.uid], self.reverse)
        self.assertIs(self.graph.relationships[self.unrelated.uid], self.unrelated)

    def test_summary_sorts_and_deduplicates_labels_and_predicates(self):
        self.assertEqual(self.graph.to_dict(), {
            "image_id": "frame",
            "source": "detector",
            "num_objects": 3,
            "num_relationships": 3,
            "labels": ["cat", "dog"],
            "predicates": ["above", "near"],
        })

    def test_merge_combines_graph_contents_using_dictionary_keys(self):
        other = SceneGraph("frame")
        bird = other.add_object(SceneObject("bird"))
        merged = SceneGraph.merge([self.graph, other])

        self.assertEqual(set(merged.objects), {*self.graph.objects, bird.uid})
        self.assertEqual(set(merged.relationships), set(self.graph.relationships))

    def test_merging_no_graphs_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "No graphs"):
            SceneGraph.merge([])

    def test_confidence_filter_includes_threshold_and_removes_dangling_edges(self):
        filtered = self.graph.filter_by_confidence(0.8)

        self.assertEqual(filtered.image_id, self.graph.image_id)
        self.assertEqual(filtered.source, self.graph.source)
        self.assertEqual(set(filtered.objects), {self.dog.uid, self.cat.uid})
        self.assertEqual(list(filtered.relationships), [self.forward.uid])
        self.assertEqual(len(self.graph.objects), 3)
        self.assertEqual(len(self.graph.relationships), 3)

    def test_confidence_filter_removes_only_the_low_confidence_parallel_edge(self):
        low_confidence = self.graph.add_relationship(
            Relationship(self.dog.uid, "near", self.cat.uid, confidence=0.1)
        )

        filtered = self.graph.filter_by_confidence(0.8)

        self.assertEqual(list(filtered.relationships), [self.forward.uid])
        self.assertIn(low_confidence.uid, self.graph.relationships)

    def test_visualisation_uses_current_labels_and_predicates(self):
        self.graph.relationships = {self.forward.uid: self.forward}
        self.dog.labels = "hound"
        self.forward.predicates = "on"
        for render in (visualise_graph, SceneGraph.visualise):
            with self.subTest(render=render):
                with patch("EasySceneGraphFusion.core.visualisation._draw_network") as draw:
                    render(self.graph, show_plot=False)

                network = draw.call_args.kwargs["network"]
                self.assertEqual(network.nodes[self.dog.uid]["label"], "hound")
                self.assertEqual(network[self.dog.uid][self.cat.uid]["label"], "on")
                self.assertFalse(draw.call_args.kwargs["show_plot"])

    def test_visualisation_method_forwards_all_options(self):
        axis = object()
        subsets = {"first": 0, "second": 1}
        with patch("EasySceneGraphFusion.core.visualisation.visualise_graph") as render:
            self.graph.visualise(
                False, False, SceneGraphShape.MULTIPARTITE, subsets, axis, False
            )

        render.assert_called_once_with(
            self.graph, node_labels=False, edge_labels=False,
            shape=SceneGraphShape.MULTIPARTITE, subsets=subsets, axis=axis, show_plot=False,
        )

    def test_standalone_visualisation_renders_on_requested_axis(self):
        figure, axis = plt.subplots()
        self.addCleanup(plt.close, figure)
        with patch("EasySceneGraphFusion.core.visualisation.plt.show") as show:
            visualise_graph(self.graph, axis=axis, show_plot=False)
            figure.canvas.draw()
        self.assertTrue(axis.collections)
        self.assertIn("dog", [text.get_text() for text in axis.texts])
        show.assert_not_called()

    def test_standalone_visualisation_can_hide_labels_and_show_plot(self):
        figure, axis = plt.subplots()
        self.addCleanup(plt.close, figure)
        with patch("EasySceneGraphFusion.core.visualisation.plt.show") as show:
            visualise_graph(
                self.graph, node_labels=False, edge_labels=False,
                shape=SceneGraphShape.RANDOM, axis=axis,
            )
            figure.canvas.draw()
        self.assertTrue(axis.collections)
        self.assertFalse(axis.texts)
        show.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()