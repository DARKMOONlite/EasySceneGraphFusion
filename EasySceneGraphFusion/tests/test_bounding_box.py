import unittest

from EasySceneGraphFusion.base.classes import BoundingBox


class BoundingBoxTests(unittest.TestCase):
    def test_coordinate_constructors_describe_the_same_rectangle(self):
        box = BoundingBox.from_xywh(2, 4, 8, 6)

        self.assertEqual(box, BoundingBox.from_cxcywh(6, 7, 8, 6))
        self.assertEqual(box, BoundingBox(2, 4, 10, 10))
        self.assertEqual(box.centre, (6, 7))
        self.assertEqual(box.area, 48)

    def test_partial_overlap_is_symmetric(self):
        first = BoundingBox(0, 0, 4, 4)
        second = BoundingBox(2, 2, 6, 6)

        self.assertEqual(first.intersection_area(second), 4)
        self.assertEqual(second.intersection_area(first), 4)
        self.assertAlmostEqual(first.iou(second), 1 / 7)
        self.assertAlmostEqual(second.iou(first), 1 / 7)
        self.assertEqual(first.iou(first), 1)

    def test_disjoint_touching_and_degenerate_boxes_have_no_overlap(self):
        box = BoundingBox(0, 0, 10, 10)
        for other in (
            BoundingBox(20, 20, 30, 30),
            BoundingBox(10, 0, 20, 10),
            BoundingBox(2, 2, 2, 8),
            BoundingBox(8, 2, 2, 8),
        ):
            with self.subTest(other=other):
                self.assertEqual(box.intersection_area(other), 0)
                self.assertEqual(box.iou(other), 0)
        empty = BoundingBox(0, 0, 0, 0)
        self.assertEqual(empty.iou(empty), 0)
        self.assertEqual(BoundingBox(8, 2, 2, 8).area, 0)

    def test_containment_uses_the_other_boxes_area_and_includes_threshold(self):
        outer = BoundingBox(0, 0, 10, 10)
        inner = BoundingBox(2, 2, 4, 4)
        partially_inside = BoundingBox(1, 0, 11, 10)

        self.assertTrue(outer.contains(inner))
        self.assertFalse(inner.contains(outer))
        self.assertTrue(outer.contains(partially_inside, threshold=0.9))
        self.assertFalse(outer.contains(partially_inside, threshold=0.91))
        self.assertFalse(outer.contains(BoundingBox(2, 2, 2, 4), threshold=0))
