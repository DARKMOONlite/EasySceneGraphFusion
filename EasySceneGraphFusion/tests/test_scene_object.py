import unittest

from EasySceneGraphFusion.core.classes import SceneObject


class SceneObjectTests(unittest.TestCase):
    def test_labels_are_stripped_and_lowercased(self):
        for label, expected in (("  Traffic LIGHT \n", "traffic light"), ("DOG", "dog"), (" ", "")):
            with self.subTest(label=label):
                self.assertEqual(SceneObject(label).label, expected)
