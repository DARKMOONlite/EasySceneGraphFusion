import importlib
import json
import os
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from EasySceneGraphFusion.cli.compare import main as compare_main
from EasySceneGraphFusion.fusion.comparison import compare_paths, compare_scene_graphs
from EasySceneGraphFusion.cli.filter import process_folder
from EasySceneGraphFusion.cli.fuse import main as fuse
from EasySceneGraphFusion.cli.overlay import main as overlay_main
from EasySceneGraphFusion.core import (
    BoundingBox,
    Relationship,
    SceneGraph,
    SceneObject,
    load_scene_graph_json,
    scene_graph_to_dict,
)
from EasySceneGraphFusion.core.visualisation import overlay_graph
from EasySceneGraphFusion.fusion import SceneGraphFusion, WuPalmerStandardiser


class CliCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        nlp = lambda text: [SimpleNamespace(lemma_=word) for word in text.split()]
        self.enterContext(patch("EasySceneGraphFusion.fusion.standardiser.spacy.load", return_value=nlp))
        self.enterContext(patch("EasySceneGraphFusion.fusion.wordnet.wup_confidence", return_value=0.0))
        self.enterContext(patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=0.0))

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
        self.assertEqual(dog.labels, {"dog": 1.0})
        self.assertEqual(list(graph.relationships), [relationship.uid])
        self.assertIs(graph.relationships[relationship.uid], relationship)
        self.assertEqual(relationship.predicates, {"near": 1.0})
        self.assert_graph_integrity(graph)

    def test_standardisation_updates_label_lookups_summary_and_export(self):
        graph = SceneGraph("labels")
        dog = graph.add_object(SceneObject(" Dogs ", attributes=["brown"]))
        standardiser = WuPalmerStandardiser()
        standardiser._lemmatise = Mock(return_value="dog")

        standardiser.standardise(graph)

        self.assertEqual(dog.labels, {"dog": 1.0})
        self.assertEqual(graph.objects_by_label("DOG"), [dog])
        self.assertEqual(graph.objects_by_label("dogs"), [])
        self.assertEqual(graph.to_dict()["labels"], ["dog"])
        self.assertEqual(scene_graph_to_dict(graph)["objects"][0]["label"], {"dog": 1.0})
        self.assertEqual(dog.attributes, ["brown"])

    def test_filter_blacklists_standardised_object_label(self):
        input_path = self.root / "input" / "frame.json"
        self.write_graph(input_path)
        output_root = self.root / "output"

        process_folder(self.root / "input", output_root, {"person"}, set())

        graph = load_scene_graph_json(output_root / "frame.json")
        self.assertEqual([obj.best_label for obj in graph.objects.values()], ["bicycle"])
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
            self.assertEqual([obj["label"] for obj in output["objects"]], [{"person": 1.0}, {"bicycle": 1.0}])
            self.assertEqual([rel["predicate"] for rel in output["relationships"]], [{"on": 1.0}])
            self.assertEqual(output["relationships"][0]["subject_id"], "0")
            self.assertEqual(output["relationships"][0]["object_id"], "1")

    def test_compare_matches_dictionary_backed_graphs_after_standardisation(self):
        path_a, path_b = self.root / "a.json", self.root / "b.json"
        self.write_graph(path_a)
        self.write_graph(path_b, label="person")
        standardiser = WuPalmerStandardiser()
        standardiser.set_forced_synonym_maps({"man": "person", "bike": "bicycle"}, {"above": "on"})

        result = compare_paths(path_a, path_b, standardiser)

        self.assertEqual(result.matched_count, 1)
        self.assertEqual(result.comparison.objects.shared_count, 2)
        self.assertEqual(result.comparison.relationships.shared_count, 1)
        self.assertEqual(result.changed_count, 0)

    def test_comparison_api_counts_duplicate_and_directed_relationships(self):
        path = self.write_graph_path()
        graph_a = load_scene_graph_json(path)
        graph_b = load_scene_graph_json(path)
        edge_a = next(iter(graph_a.relationships.values()))
        edge_b = next(iter(graph_b.relationships.values()))
        graph_a.add_relationship(Relationship(
            edge_a.subject_uid, edge_a.predicates, edge_a.object_uid
        ))
        graph_b.add_relationship(Relationship(
            edge_b.object_uid, edge_b.predicates, edge_b.subject_uid
        ))

        result = compare_scene_graphs(graph_a, graph_b)

        self.assertEqual(result.objects.shared_count, 2)
        self.assertEqual(result.relationships.shared_count, 1)
        self.assertEqual(result.relationships.only_in_a, 1)
        self.assertEqual(result.relationships.only_in_b, 1)
        self.assertEqual(result.overall.similarity, 0.75)

    def test_comparison_api_accepts_matching_thresholds_without_a_fusion_engine(self):
        cases = (
            ("overlap accepted", BoundingBox(5, 0, 15, 10), 0.3, 0.7, True, 1),
            ("overlap rejected", BoundingBox(5, 0, 15, 10), 0.4, 0.7, True, 0),
            ("semantic rejected", BoundingBox(0, 0, 10, 10), 0.3, 0.71, True, 0),
            ("overlap disabled", BoundingBox(20, 0, 30, 10), 0.3, 0.7, False, 1),
            ("missing box", None, 0.3, 0.7, True, 1),
        )
        for name, bbox, iou, semantic, overlap, expected in cases:
            with self.subTest(name=name):
                first, second = SceneGraph("frame"), SceneGraph("frame")
                first.add_object(SceneObject("dog", bbox=BoundingBox(0, 0, 10, 10)))
                second.add_object(SceneObject("hound", bbox=bbox))
                with patch("EasySceneGraphFusion.fusion.matching.wup_confidence", return_value=0.7):
                    result = compare_scene_graphs(
                        first, second, iou_threshold=iou, semantic_threshold=semantic,
                        require_spatial_overlap=overlap,
                    )
                self.assertEqual(result.objects.shared_count, expected)

    def test_comparison_api_matches_relative_paths_and_counts_unique_files(self):
        root_a, root_b = self.root / "a", self.root / "b"
        self.write_graph(root_a / "nested" / "frame.json")
        self.write_graph(root_b / "nested" / "frame.json")
        self.write_graph(root_a / "a-only.json")
        self.write_graph(root_b / "b-only.json")

        result = compare_paths(
            root_a, root_b, WuPalmerStandardiser()
        )

        self.assertEqual(result.matched_count, 1)
        self.assertEqual(result.graph_a_only_count, 1)
        self.assertEqual(result.graph_b_only_count, 1)
        self.assertEqual(result.changed_count, 0)
        self.assertEqual(result.comparison.overall.similarity, 1.0)

    def test_compare_cli_uses_comparison_api_and_prints_results(self):
        path_a, path_b = self.root / "a.json", self.root / "b.json"
        self.write_graph(path_a)
        self.write_graph(path_b, label="person")
        with patch("EasySceneGraphFusion.cli.compare.install_wordnet"):
            with patch("sys.argv", ["compare", str(path_a), str(path_b)]):
                with redirect_stdout(StringIO()) as output:
                    compare_main()

        self.assertIn("Matched scene graphs: 1", output.getvalue())
        self.assertIn("Scene graphs with differences: 0", output.getvalue())
        self.assertIn("| Overall | 3 | 3 | 3 | 0 | 0 | 100.0% |", output.getvalue())

    def test_compare_cli_passes_iou_threshold_to_shared_matching(self):
        path_a, path_b = self.root / "a.json", self.root / "b.json"
        self.write_graph(path_a)
        data = self.write_graph(path_b)
        data["objects"][0]["bbox"] = [10, 15, 30, 45]
        path_b.write_text(json.dumps(data))
        with patch("EasySceneGraphFusion.cli.compare.install_wordnet"):
            with patch("sys.argv", [
                "compare", str(path_a), str(path_b), "--iou-threshold", "0.9",
            ]):
                with redirect_stdout(StringIO()) as output:
                    compare_main()

        self.assertIn("Scene graphs with differences: 1", output.getvalue())
        self.assertIn("| Objects | 2 | 2 | 1 | 1 | 1 | 50.0% |", output.getvalue())
        self.assertIn("| Relationships | 1 | 1 | 0 | 1 | 1 | 0.0% |", output.getvalue())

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
        self.assertEqual({obj.best_label for obj in graph.objects.values()}, {"person", "bicycle"})
        self.assert_graph_integrity(graph)
        self.assertEqual(len(scene_graph_to_dict(graph)["relationships"]), 1)

    def test_strict_standardisation_before_fusion_preserves_graph_dictionaries(self):
        graph = load_scene_graph_json(self.write_graph_path())
        standardiser = WuPalmerStandardiser()
        standardiser.set_vocabulary({"person"}, {"on"}, strict=True)
        standardiser.set_forced_synonym_maps({"man": "person"}, {"above": "on"})
        standardiser.standardise(graph)

        merged = SceneGraphFusion().merge_scene_graphs([graph])

        self.assertEqual([obj.best_label for obj in merged.objects.values()], ["person"])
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

        result = overlay_graph(graph, image)

        self.assertEqual(result.size, image.size)
        self.assertNotEqual(result.getpixel((5, 25)), (255, 255, 255))
        self.assertNotEqual(result.getpixel((30, 30)), (255, 255, 255))
        self.assertEqual(image.getpixel((5, 25)), (255, 255, 255))

    def test_overlay_keeps_parallel_predicates_in_one_label(self):
        graph = load_scene_graph_json(self.write_graph_path())
        relationship = next(iter(graph.relationships.values()))
        extra = graph.add_relationship(Relationship(
            relationship.subject_uid, "in", relationship.object_uid
        ))
        image = Image.new("RGB", (200, 100), "white")
        with patch.object(ImageDraw.ImageDraw, "text", autospec=True) as text:
            overlay_graph(graph, image)
        labels = [call.args[2] for call in text.call_args_list]
        self.assertIn("above, in", labels)
        self.assertNotIn("above", labels)
        self.assertNotIn("in", labels)

        both = overlay_graph(graph, image)
        graph.remove_relationship(extra.uid)
        self.assertNotEqual(both.tobytes(), overlay_graph(graph, image).tobytes())

    def test_overlay_backgrounds_contain_object_and_relationship_text(self):
        graph = load_scene_graph_json(self.write_graph_path())
        next(iter(graph.objects.values())).labels = "person"
        image = Image.new("RGB", (200, 100), "white")
        draw = ImageDraw.Draw(image)
        with patch("EasySceneGraphFusion.core.visualisation.ImageDraw.Draw", return_value=draw):
            with patch.object(draw, "rectangle", wraps=draw.rectangle) as rectangle:
                with patch.object(draw, "text", wraps=draw.text) as text:
                    overlay_graph(graph, image)
        backgrounds = [
            call.args[0] for call in rectangle.call_args_list
            if call.kwargs.get("fill") == "black"
        ]
        self.assertEqual(len(backgrounds), len(text.call_args_list))
        for background, call in zip(backgrounds, text.call_args_list):
            with self.subTest(label=call.args[1]):
                left, top, right, bottom = draw.textbbox(
                    call.args[0], call.args[1], font=call.kwargs["font"]
                )
                self.assertLessEqual(background[0], left)
                self.assertLessEqual(background[1], top)
                self.assertGreaterEqual(background[2], right)
                self.assertGreaterEqual(background[3], bottom)

    def test_overlay_cli_rejects_source_image_and_aliases(self):
        graph_path = self.write_graph_path()
        image_path = self.root / "frame.png"
        Image.new("RGB", (64, 64), "white").save(image_path)
        original = image_path.read_bytes()
        symlink = self.root / "alias.png"
        symlink.symlink_to(image_path)
        hardlink = self.root / "hardlink.png"
        os.link(image_path, hardlink)
        for output in (image_path, symlink, hardlink):
            with self.subTest(output=output):
                with patch("sys.argv", ["overlay", str(graph_path), str(output)]):
                    with redirect_stderr(StringIO()) as stderr:
                        with self.assertRaises(SystemExit) as error:
                            overlay_main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("output must not overwrite the source image", stderr.getvalue())
                self.assertEqual(image_path.read_bytes(), original)

    def test_overlay_cli_saves_a_separate_annotated_image(self):
        graph_path = self.write_graph_path()
        image_path = self.root / "frame.png"
        Image.new("RGB", (64, 64), "white").save(image_path)
        original = image_path.read_bytes()
        output = self.root / "output" / "annotated.png"
        with patch("sys.argv", ["overlay", str(graph_path), str(output)]):
            overlay_main()
        self.assertEqual(image_path.read_bytes(), original)
        with Image.open(output) as annotated:
            self.assertEqual(annotated.size, (64, 64))
            self.assertNotEqual(annotated.getpixel((5, 25)), (255, 255, 255))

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
        self.assertEqual({obj.best_label for obj in graph.objects.values()}, {"person", "bicycle"})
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
