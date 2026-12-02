import unittest
from types import SimpleNamespace
from unittest.mock import patch

from EasySceneGraphFusion.fusion.fast_text import FastTextStandardiser


class FastTextStandardiserTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch(
            "EasySceneGraphFusion.fusion.standardiser.spacy.load",
            return_value=lambda text: [SimpleNamespace(lemma_=text)],
        ))
        self.enterContext(patch("EasySceneGraphFusion.fusion.fast_text.fasttext"))

    def test_highest_scoring_candidate_is_selected_at_the_threshold(self):
        standardiser = FastTextStandardiser(ft_threshold=0.85)
        standardiser.set_vocabulary({"car", "truck"}, strict=True)
        with patch(
            "EasySceneGraphFusion.fusion.fast_text.fasttext_confidence",
            side_effect=lambda model, term, candidate: {"car": 0.8, "truck": 0.85}[candidate],
        ):
            self.assertEqual(standardiser.canonicalise_label("vehicle"), "truck")

    def test_candidates_below_threshold_are_rejected_in_strict_mode(self):
        standardiser = FastTextStandardiser(ft_threshold=0.9)
        standardiser.set_vocabulary({"car"}, strict=True)
        with patch("EasySceneGraphFusion.fusion.fast_text.fasttext_confidence", return_value=0.89):
            self.assertIsNone(standardiser.canonicalise_label("vehicle"))
        self.assertEqual(standardiser.label_vocabulary, {"car"})

    def test_equal_scores_are_resolved_deterministically(self):
        standardiser = FastTextStandardiser()
        standardiser.set_vocabulary({"truck", "car"}, strict=True)
        with patch("EasySceneGraphFusion.fusion.fast_text.fasttext_confidence", return_value=0.95):
            self.assertEqual(standardiser.canonicalise_label("vehicle"), "car")

    def test_no_semantic_match_learns_the_label_in_non_strict_mode(self):
        standardiser = FastTextStandardiser()
        standardiser.set_vocabulary({"car"})
        with patch("EasySceneGraphFusion.fusion.fast_text.fasttext_confidence", return_value=0.1):
            self.assertEqual(standardiser.canonicalise_label("dog"), "dog")
        self.assertEqual(standardiser.label_vocabulary, {"car", "dog"})
