import unittest

from EasySceneGraphFusion.core.classes import SceneObject


class SceneObjectTests(unittest.TestCase):
    def test_labels_are_stripped_and_lowercased(self):
        for label, expected in (("  Traffic LIGHT \n", "traffic light"), ("DOG", "dog")):
            with self.subTest(label=label):
                self.assertEqual(SceneObject(label).labels, {expected: 1.0})

    def test_candidate_validation_normalisation_and_assignment(self):
        obj = SceneObject({" DOG ": 2, "dog": 1, "wolf": 1, "cat": 0})
        self.assertEqual(obj.labels, {"dog": 0.75, "wolf": 0.25})
        obj.labels = {"wolf": 1, "dog": 1}
        self.assertEqual(obj.best_label, "dog")
        for scores in (" ", {}, {"dog": 0}, {"dog": -1}, {"dog": float("nan")},
                       {"dog": float("inf")}, {"dog": True}, {"": 1}, {"dog": "1"},
                       {"dog": 10 ** 400}, []):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                SceneObject(scores)
        self.assertEqual(SceneObject({"dog": 1e308, "DOG": 1e308}).labels, {"dog": 1.0})

    def test_reassigning_normalised_scores_does_not_change_them(self):
        obj = SceneObject({
            "dog": 0.8444218515250481, "wolf": 0.7579544029403025,
            "cat": 0.420571580830845, "fox": 0.25891675029296335,
            "bear": 0.5112747213686085,
        })
        expected = dict(obj.labels)
        obj.labels = obj.labels
        self.assertEqual(obj.labels, expected)
