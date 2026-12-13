import math
import unittest

from control.cone_core import cone_center_drive, _smooth_and_limit_angle
from control.stanley import StanleyController
from demo import corridor


class ConeTests(unittest.TestCase):
    def test_centered(self):
        result = cone_center_drive(corridor(), {})
        self.assertTrue(result['debug']['target_detected'])
        self.assertAlmostEqual(result['angle'], 0, places=5)

    def test_mirrored_targets(self):
        left, right = [cone_center_drive(corridor(y), {})['angle'] for y in (.4, -.4)]
        self.assertLess(left, 0)
        self.assertAlmostEqual(left, -right, places=5)

    def test_limit_then_smooth(self):
        state = {}
        self.assertAlmostEqual(_smooth_and_limit_angle(-114, state), -70.2)
        self.assertAlmostEqual(_smooth_and_limit_angle(0, state), -70.2 * .22)

    def test_front_stop(self):
        self.assertEqual(cone_center_drive(corridor(front=.15), {})['speed'], 0)


class LaneTests(unittest.TestCase):
    def test_center_and_sign(self):
        lane = StanleyController()
        self.assertEqual(lane.step(320, 0, 4), 0)
        expected = math.degrees(math.atan2(20 * 1.9 / 650, 3)) * 5 / 3
        self.assertAlmostEqual(lane.step(340, 0, 4), expected)

    def test_speed_and_scenario(self):
        lane = StanleyController()
        for args, k in [((4,), 1), ((12,), .65), ((12, True), .90), ((12, True, True), 1.8)]:
            lane.step(320, 0, *args)
            self.assertAlmostEqual(lane.current_k, k)

    def test_opposing_heading_and_rate_limit(self):
        lane = StanleyController()
        self.assertEqual(lane.step(640, -.01, 4), 15)
        self.assertTrue(lane.last_heading_cte_conflict)
        self.assertEqual(lane.step(0, 0, 4), 0)

    def test_invalid_sample(self):
        with self.assertRaises(ValueError):
            StanleyController().step(math.nan, 0, 5)
