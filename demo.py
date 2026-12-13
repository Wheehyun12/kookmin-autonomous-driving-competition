"""Synthetic inputs only. This script has no hardware output."""
import math
from types import SimpleNamespace

from control.cone_core import cone_center_drive
from control.stanley import StanleyController


def corridor(offset=0.0, front=None):
    ranges = [math.inf] * 1440
    step = 2 * math.pi / len(ranges)
    for x in (1.0, 2.0, 3.0, 4.0):
        for y in (-2.2 + offset, 2.2 + offset):
            index = round(math.atan2(y, x) / step)
            for shift in (-1, 0, 1):
                ranges[index + shift] = math.hypot(x, y)
    if front is not None:
        ranges[0] = front
    return SimpleNamespace(ranges=ranges, angle_min=0.0, angle_increment=step,
                           range_min=0.05, range_max=10.0)


if __name__ == "__main__":
    for offset in (-0.4, 0.0, 0.4):
        output = cone_center_drive(corridor(offset), {})
        print(f"offset={offset:+.1f} m, angle={output['angle']:.2f}, "
              f"speed={output['speed']}, reason={output['reason']}")
    lane = StanleyController()
    for px in (320, 352, 370, 330, 320):
        print(f"center={px}px, command={lane.step(px, 0.0, 6.0):.2f}")
