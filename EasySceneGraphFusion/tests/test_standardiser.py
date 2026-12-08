import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from EasySceneGraphFusion.core.classes import Relationship, SceneGraph, SceneObject
from EasySceneGraphFusion.core.io import scene_graph_to_dict
from EasySceneGraphFusion.fusion.blacklist import blacklist_scene_graph
from EasySceneGraphFusion.fusion.standardiser import Standardiser


class NoMatchStandardiser(Standardiser):
    def _find_match(self, term, candidates):
        return None


class StandardiserTests(unittest.TestCase):
    def setUp(self):
        lemmas = {"dogs": "dog", "standing": "stand"}
        self.nlp = Mock(side_effect=lambda text: [
            SimpleNamespace(lemma_=lemmas.get(word, word)) for word in text.split()
        ])
        self.enterContext(patch("EasySceneGraphFusion.fusion.standardiser.spacy.load", return_value=self.nlp))
        self.standardiser = NoMatchStandardiser()

    def test_missing_model_has_an_actionable_error(self):
        with patch("EasySceneGraphFusion.fusion.standardiser.spacy.load", side_effect=OSError):
            with self.assertRaisesRegex(RuntimeError, "python -m spacy download missing_model"):
                NoMatchStandardiser(spacy_model="missing_model")

    def test_normalisation_lemmatises_multiword_labels_and_predicates(self):
        self.assertEqual(self.standardiser.canonicalise_label("  Brown DOGS "), "brown dog")
        self.assertEqual(self.standardiser.canonicalise_predicate(" Standing BESIDE "), "stand beside")

    def test_forced_synonyms_are_applied_before_lemmatisation(self):
        self.standardiser.set_forced_synonym_maps({"hound": "dog"}, {"beside": "near"})

        self.assertEqual(self.standardiser.canonicalise_label(" HOUND "), "dog")
        self.assertEqual(self.standardiser.canonicalise_predicate("Beside"), "near")
        self.nlp.assert_not_called()

    def test_lemmatised_values_can_match_a_strict_vocabulary(self):
        self.standardiser.set_vocabulary({"dog"}, {"stand"}, strict=True)

        self.assertEqual(self.standardiser.canonicalise_label("dogs"), "dog")
        self.assertEqual(self.standardiser.canonicalise_predicate("standing"), "stand")
        self.assertIsNone(self.standardiser.canonicalise_label("cat"))
        self.assertIsNone(self.standardiser.canonicalise_predicate("near"))
        self.assertEqual(self.standardiser.label_vocabulary, {"dog"})
        self.assertEqual(self.standardiser.predicate_vocabulary, {"stand"})

    def test_non_strict_mode_learns_new_values(self):
        self.standardiser.set_strict(True)
        self.assertIsNone(self.standardiser.canonicalise_label("dogs"))
        self.standardiser.set_strict(False)

        self.assertEqual(self.standardiser.canonicalise_label("dogs"), "dog")
        self.assertEqual(self.standardiser.canonicalise_predicate("standing"), "stand")
        self.assertEqual(self.standardiser.label_vocabulary, {"dog"})
        self.assertEqual(self.standardiser.predicate_vocabulary, {"stand"})

    def test_custom_matcher_can_resolve_an_unknown_label_in_strict_mode(self):
        self.standardiser.set_vocabulary({"vehicle"}, strict=True)
        self.standardiser._find_match = Mock(return_value="vehicle")

        self.assertEqual(self.standardiser.canonicalise_label("car"), "vehicle")
        self.assertEqual(self.standardiser.label_vocabulary, {"vehicle"})

    def test_standardise_updates_labels_and_predicates_in_place(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject("dogs"))
        cat = graph.add_object(SceneObject("cat"))
        relationship = graph.add_relationship(Relationship(dog.uid, "standing", cat.uid))
        relationship_uid = relationship.uid

        result = self.standardiser.standardise(graph)

        self.assertIs(result, graph)
        self.assertIs(graph.objects[dog.uid], dog)
        self.assertEqual(dog.labels, {"dog": 1.0})
        self.assertIs(graph.relationships[relationship_uid], relationship)
        self.assertEqual(relationship.uid, relationship_uid)
        self.assertEqual(relationship.predicates, {"stand": 1.0})

    def test_standardisation_keeps_distinct_relationship_ids_when_predicates_converge(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject("dog"))
        cat = graph.add_object(SceneObject("cat"))
        near = graph.add_relationship(Relationship(dog.uid, "near", cat.uid))
        beside = graph.add_relationship(Relationship(dog.uid, "beside", cat.uid))
        self.standardiser.set_forced_synonym_maps(forced_pred_syn_map={"beside": "near"})

        self.standardiser.standardise(graph)

        self.assertEqual(set(graph.relationships), {near.uid, beside.uid})
        self.assertEqual([rel.predicates for rel in graph.relationships.values()], [{"near": 1.0}, {"near": 1.0}])

    def test_standardised_predicate_is_used_in_summary_export_and_blacklist(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject("dog"))
        cat = graph.add_object(SceneObject("cat"))
        relationship = graph.add_relationship(Relationship(dog.uid, "above", cat.uid))
        self.standardiser.set_forced_synonym_maps(forced_pred_syn_map={"above": "on"})

        self.standardiser.standardise(graph)

        self.assertEqual(relationship.predicates, {"on": 1.0})
        self.assertEqual(graph.to_dict()["predicates"], ["on"])
        self.assertEqual(scene_graph_to_dict(graph)["relationships"][0]["predicate"], {"on": 1.0})
        blacklist_scene_graph(graph, relationship_blacklist={"on"})
        self.assertFalse(graph.relationships)
        self.assertEqual(len(graph.objects), 2)

    def test_strict_standardisation_removes_unknown_objects_and_incident_edges(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject("dog"))
        cat = graph.add_object(SceneObject("cat"))
        graph.add_relationship(Relationship(dog.uid, "near", cat.uid))
        self.standardiser.set_vocabulary({"dog"}, {"near"}, strict=True)

        self.standardiser.standardise(graph)

        self.assertEqual(list(graph.objects), [dog.uid])
        self.assertFalse(graph.relationships)

    def test_strict_standardisation_removes_only_unknown_predicates(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject("dog"))
        cat = graph.add_object(SceneObject("cat"))
        retained = graph.add_relationship(Relationship(dog.uid, "near", cat.uid))
        graph.add_relationship(Relationship(dog.uid, "unknown", cat.uid))
        self.standardiser.set_vocabulary({"dog", "cat"}, {"near"}, strict=True)

        self.standardiser.standardise(graph)

        self.assertEqual(len(graph.objects), 2)
        self.assertEqual(list(graph.relationships.values()), [retained])

    def test_candidates_collapse_and_filter_without_losing_valid_endpoints(self):
        graph = SceneGraph("frame")
        dog = graph.add_object(SceneObject({"dogs": 2, "hound": 1, "cat": 1, "unknown": 1}))
        cat = graph.add_object(SceneObject("cat"))
        rel = graph.add_relationship(Relationship(dog.uid, {"beside": 2, "near": 1, "unknown": 1}, cat.uid))
        self.standardiser.set_vocabulary({"dog", "cat"}, {"near"}, strict=True)
        self.standardiser.set_forced_synonym_maps({"hound": "dog"}, {"beside": "near"})

        self.standardiser.standardise(graph)

        self.assertEqual(set(dog.labels), {"cat", "dog"})
        self.assertAlmostEqual(dog.labels["cat"], 0.25)
        self.assertAlmostEqual(dog.labels["dog"], 0.75)
        self.assertEqual(rel.predicates, {"near": 1.0})
        blacklist_scene_graph(graph, {"dog"}, {"above"})
        self.assertEqual(dog.labels, {"cat": 1.0})
        self.assertIn(rel.uid, graph.relationships)
        rel.predicates = {"near": 3, "on": 1}
        blacklist_scene_graph(graph, relationship_blacklist={"near"})
        self.assertEqual(rel.predicates, {"on": 1.0})
        blacklist_scene_graph(graph, {"cat"})
        self.assertFalse(graph.objects)
        self.assertFalse(graph.relationships)
