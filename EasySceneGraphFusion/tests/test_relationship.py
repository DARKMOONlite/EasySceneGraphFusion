import unittest
from uuid import uuid4

from EasySceneGraphFusion.core.classes import Relationship


class RelationshipTests(unittest.TestCase):
    def test_predicates_are_stripped_and_lowercased(self):
        for predicate, expected in (("  Next TO \n", "next to"), ("ABOVE", "above")):
            with self.subTest(predicate=predicate):
                relationship = Relationship(uuid4(), predicate, uuid4())
                self.assertEqual(relationship.predicates, {expected: 1.0})

    def test_candidate_scores_are_normalised_on_construction_and_assignment(self):
        relationship = Relationship(uuid4(), {" ON ": 3, "above": 1}, uuid4())
        self.assertEqual(relationship.predicates, {"above": 0.25, "on": 0.75})
        self.assertEqual(relationship.best_predicate, "on")
        relationship.predicates = {"near": 1, "above": 1}
        self.assertEqual(relationship.best_predicate, "above")
        with self.assertRaises(ValueError):
            relationship.predicates = {"on": -1}
