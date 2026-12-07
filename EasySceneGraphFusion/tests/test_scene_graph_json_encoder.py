import json
import unittest
from uuid import uuid4

from EasySceneGraphFusion.core.classes import SceneGraphJsonEncoder


class SceneGraphJsonEncoderTests(unittest.TestCase):
    def test_serialises_nested_uuid_values(self):
        uid = uuid4()

        encoded = json.dumps({"objects": [{"uid": uid}], "count": 1}, cls=SceneGraphJsonEncoder)

        self.assertEqual(json.loads(encoded), {"objects": [{"uid": str(uid)}], "count": 1})

    def test_unsupported_values_still_raise_type_error(self):
        with self.assertRaises(TypeError):
            json.dumps({"unsupported": object()}, cls=SceneGraphJsonEncoder)
