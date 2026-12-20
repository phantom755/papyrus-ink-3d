import unittest

from papyrus_ink.audit import verify_boxes


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.registry = {"a": {"scan": "url", "shape_zyx": [901, 800, 1200]}}
        self.row = {
            "scroll": "a",
            "scan": "url",
            "low": [900, 40, 464],
            "part": "train",
        }

    def test_end_exactly_at_first_reserved_voxel_is_permitted(self):
        checked = verify_boxes([self.row], self.registry)
        self.assertEqual(checked["listed_volumes"]["a"]["max_stop_z_with_halo"], 600)

    def test_one_voxel_of_halo_in_reserved_region_rejected(self):
        for part in ("train", "validation"):
            row = dict(self.row, part=part, low=[100, 150, 465])
            with self.assertRaisesRegex(ValueError, "Reserved-region"):
                verify_boxes([row], self.registry)

    def test_alternate_scan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "alternate scan"):
            verify_boxes([dict(self.row, scan="alternate_url")], self.registry)

    def test_all_dimensions_checked_in_xyz_order(self):
        for low in ([1073, 50, 15], [900, 673, 15], [-2, 60, 200], [12, 5]):
            with self.assertRaises(ValueError):
                verify_boxes([dict(self.row, low=low)], self.registry)
