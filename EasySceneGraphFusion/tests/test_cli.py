import importlib
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from EasySceneGraphFusion.cli.compare import compare_paths
from EasySceneGraphFusion.cli.filter import process_folder
from EasySceneGraphFusion.cli.fuse import main as fuse
from EasySceneGraphFusion.cli.overlay import overlay
from EasySceneGraphFusion.fusion import (
    Relationship,
    SceneGraph,
    SceneGraphFusion,
    SceneObject,
    WuPalmerStandardiser,
    load_scene_graph_json,
    scene_graph_to_dict,
)


class CliCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        nlp = lambda text: [SimpleNamespace(lemma_=word) for word in text.split()]
        self.enterContext(patch("EasySceneGraphFusion.fusion.standardiser.spacy.load", return_value=nlp))
        self.enterContext(patch("EasySceneGraphFusion.fusion.standardiser.wup_confidence", return_value=0.0))
        self.enterContext(patch("EasySceneGraphFusion.fusion.fusion.wup_confidence", return_value=0.0))

    def write_graph(self, path, *, label="man"):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "image_id": "frame",
            "objects": [
                {"id": "person-id", "label": label, "bbox": [5, 15, 25, 45]},
                {"id": "bike-id", "label": "bike", "bbox": [35, 15, 55, 45]},
            ],
            "relationships": [
                {"subject_id": "person-id", "predicate": "above", "object_id": "bike-id"},
            ],
        }
        path.write_text(json.dumps(data))
        return data

    def assert_graph_integrity(self, graph):
        self.assertIsInstance(graph.objects, dict)
        self.assertIsInstance(graph.relationships, dict)
        for uid, obj in graph.objects.items():
            self.assertEqual(uid, obj.uid)
            self.assertEqual(obj.scene_graph_id, graph.scene_graph_id)
        for uid, rel in graph.relationships.items():
            self.assertEqual(uid, rel.uid)
            self.assertIn(rel.subject_uid, graph.objects)
            self.assertIn(rel.object_uid, graph.objects)
            self.assertEqual(rel.scene_graph_id, graph.scene_graph_id)

    def test_strict_standardisation_prunes_unknown_values_and_incident_edges(self):
        graph = SceneGraph("strict")
        dog = graph.add_object(SceneObject("dogs"))
        cat = graph.add_object(SceneObject("cat"))
        unknown = graph.add_object(SceneObject("unknown"))
        relationship = graph.add_relationship(Relationship(dog.uid, "beside", cat.uid))
        graph.add_relationship(Relationship(cat.uid, "unknown", dog.uid))
        graph.add_relationship(Relationship(dog.uid, "near", unknown.uid))
        standardiser = WuPalmerStandardiser()
        standardiser.set_vocabulary({"dog", "cat"}, {"near"}, strict=True)
        standardiser.set_forced_synonym_maps({"dogs": "dog"}, {"beside": "near"})

        self.assertIs(standardiser.standardise(graph), graph)

        self.assertEqual(set(graph.objects), {dog.uid, cat.uid})
        self.assertEqual(dog.label, "dog")
        self.assertEqual(list(graph.relationships), [relationship.uid])
        self.assertIs(graph.relationships[relationship.uid], relationship)
        self.assertEqual(relationship.predicate, "near")
        self.assert_graph_integrity(graph)

    def test_standardisation_updates_label_lookups_summary_and_export(self):
        graph = SceneGraph("labels")
        dog = graph.add_object(SceneObject(" Dogs ", attributes=["brown"]))
        standardiser = WuPalmerStandardiser()
        standardiser._lemmatise = Mock(return_value="dog")

        standardiser.standardise(graph)

        self.assertEqual(dog.label, "dog")
        self.assertEqual(graph.objects_by_label("DOG"), [dog])
        self.assertEqual(graph.objects_by_label("dogs"), [])
        self.assertEqual(graph.to_dict()["labels"], ["dog"])
        self.assertEqual(scene_graph_to_dict(graph)["objects"][0]["label"], "dog")
        self.assertEqual(dog.attributes, ["brown"])

    def test_filter_blacklists_standardised_object_label(self):
        input_path = self.root / "input" / "frame.json"
        self.write_graph(input_path)
        output_root = self.root / "output"

        process_folder(self.root / "input", output_root, {"person"}, set())

        graph = load_scene_graph_json(output_root / "frame.json")
        self.assertEqual([obj.label for obj in graph.objects.values()], ["bicycle"])
        self.assertFalse(graph.relationships)
        self.assert_graph_integrity(graph)

    def test_filter_preserves_nested_batch_outputs_and_blacklist_behavior(self):
        input_path = self.root / "input" / "nested" / "graphs.json"
        data = self.write_graph(input_path)
        data["objects"].append({"id": "tree-id", "label": "tree"})
        data["relationships"].extend([
            {"subject_id": "tree-id", "predicate": "behind", "object_id": "bike-id"},
            {"subject_id": "bike-id", "predicate": "holding", "object_id": "person-id"},
        ])
        input_path.write_text(json.dumps([data, data]))
        output_root = self.root / "output"

        count = process_folder(
            self.root / "input", output_root, {" TREE "}, {"holding"}
        )

        self.assertEqual(count, 2)
        for index in range(2):
            output = json.loads((output_root / "nested" / f"graphs_{index}.json").read_text())
            self.assertEqual([obj["label"] for obj in output["objects"]], ["person", "bicycle"])
            self.assertEqual([rel["predicate"] for rel in output["relationships"]], ["on"])
            self.assertEqual(output["relationships"][0]["subject_id"], "0")
            self.assertEqual(output["relationships"][0]["object_id"], "1")

    def test_compare_matches_dictionary_backed_graphs_after_standardisation(self):
        path_a, path_b = self.root / "a.json", self.root / "b.json"
        self.write_graph(path_a)
        self.write_graph(path_b, label="person")
        standardiser = WuPalmerStandardiser()
        standardiser.set_forced_synonym_maps({"man": "person", "bike": "bicycle"}, {"above": "on"})

        result = compare_paths(path_a, path_b, standardiser, SceneGraphFusion())

        self.assertEqual(result.matched_count, 1)
        self.assertEqual(result.comparison.objects.shared_count, 2)
        self.assertEqual(result.comparison.relationships.shared_count, 1)
        self.assertEqual(result.changed_count, 0)

    def test_fusion_cli_writes_reloadable_dictionary_backed_graph(self):
        folders = [self.root / name for name in ("source-a", "source-b")]
        for folder in folders:
            self.write_graph(folder / "nested" / "frame.json")
        output = self.root / "fused"
        with redirect_stdout(StringIO()):
            fuse(Namespace(
                folders=folders, output=output, depth=2,
                iou_threshold=0.3, wup_threshold=0.85, visualise=False,
            ))

        graph = load_scene_graph_json(output / "nested" / "frame.json")
        self.assertEqual(len(graph.objects), 2)
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual({obj.label for obj in graph.objects.values()}, {"person", "bicycle"})
        self.assert_graph_integrity(graph)
        self.assertEqual(len(scene_graph_to_dict(graph)["relationships"]), 1)

    def test_strict_standardisation_before_fusion_preserves_graph_dictionaries(self):
        graph = load_scene_graph_json(self.write_graph_path())
        standardiser = WuPalmerStandardiser()
        standardiser.set_vocabulary({"person"}, {"on"}, strict=True)
        standardiser.set_forced_synonym_maps({"man": "person"}, {"above": "on"})
        standardiser.standardise(graph)

        merged = SceneGraphFusion().merge_scene_graphs([graph])

        self.assertEqual([obj.label for obj in merged.objects.values()], ["person"])
        self.assertFalse(merged.relationships)
        self.assert_graph_integrity(graph)
        self.assert_graph_integrity(merged)

    def write_graph_path(self):
        path = self.root / "frame.json"
        self.write_graph(path)
        return path

    def test_overlay_renders_dictionary_values(self):
        graph = load_scene_graph_json(self.write_graph_path())
        image = Image.new("RGB", (64, 64), "white")

        result = overlay(graph, image)

        self.assertEqual(result.size, image.size)
        self.assertNotEqual(result.getpixel((5, 25)), (255, 255, 255))
        self.assertNotEqual(result.getpixel((30, 30)), (255, 255, 255))
        self.assertEqual(image.getpixel((5, 25)), (255, 255, 255))

    def test_stabilise_tracks_detection_positions_and_exports_compressed_graph(self):
        tracker = Mock()
        tracker.update.side_effect = lambda detections, image: np.array([
            [*detection[:4], index + 10, detection[4], detection[5], index]
            for index, detection in enumerate(detections)
        ])
        tracker.plot_results.side_effect = lambda image, **kwargs: image
        base_tracker = ModuleType("boxmot.trackers.basetracker")
        base_tracker.BaseTracker = Mock
        tracker_zoo = ModuleType("boxmot.trackers.tracker_zoo")
        tracker_zoo.create_tracker = Mock(return_value=tracker)
        self.enterContext(patch.dict(sys.modules, {
            "boxmot.trackers.basetracker": base_tracker,
            "boxmot.trackers.tracker_zoo": tracker_zoo,
        }))
        cli = importlib.import_module("EasySceneGraphFusion.cli.stabilise")
        tracking = importlib.import_module("EasySceneGraphFusion.temporal.tracking")
        self.enterContext(patch("EasySceneGraphFusion.temporal.stabiliser.create_tracker", return_value=tracker))
        for index in range(2):
            self.write_graph(self.root / "graphs" / f"{index}.json")
            Image.new("RGB", (64, 64), (10, 20, 30)).save(self.root / f"{index}.png")
        output = self.root / "compressed.json"

        with redirect_stdout(StringIO()):
            cli.main([
                str(self.root / "graphs"), "--images", str(self.root),
                "-o", str(output),
            ])

        graph = load_scene_graph_json(output)
        self.assertEqual(len(graph.objects), 2)
        self.assertEqual(len(graph.relationships), 1)
        self.assertEqual({obj.label for obj in graph.objects.values()}, {"person", "bicycle"})
        # self.assertEqual(
        #     tracking.NetworkFlow._label_penalty(SceneObject("person"), SceneObject("person")), 0.0
        # )
        # self.assertEqual(
        #     tracking.NetworkFlow._label_penalty(SceneObject("person"), SceneObject("bicycle")), 1.0
        # )
        self.assertEqual(tracker.update.call_count, 2)
        detections, image = tracker.update.call_args.args
        self.assertEqual(detections.shape, (2, 6))
        self.assertEqual(image[0, 0].tolist(), [30, 20, 10])
        tracker.reset.assert_called_once()
        self.assert_graph_integrity(graph)


if __name__ == "__main__":
    unittest.main()
