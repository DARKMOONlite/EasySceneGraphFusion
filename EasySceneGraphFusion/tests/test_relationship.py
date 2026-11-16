import unittest
from uuid import uuid4

from EasySceneGraphFusion.base.classes import Relationship


class RelationshipTests(unittest.TestCase):
    def test_predicates_are_stripped_and_lowercased(self):
        for predicate, expected in (("  Next TO \n", "next to"), ("ABOVE", "above"), (" ", "")):
            with self.subTest(predicate=predicate):
                relationship = Relationship(uuid4(), predicate, uuid4())
                self.assertEqual(relationship.predicate, expected)
