"""
Footprint tracker on simulated scans: a room with a box in it, a lidar that drives and turns
while it sweeps, and one moving object. The C++ version must give the same tracks.
"""
import ctypes
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from autodriver_laser_object_segmentation.footprint_tracker import (  # noqa: E402
    NUM_SWEEP_POSES, FootprintTracker, WallMap)
from test_laser_obstacle_detector_core import load_cpp_lib  # noqa: E402

BEAMS = 624
ANGLE_MIN = -math.pi
INCREMENT = 2.0 * math.pi / BEAMS
SWEEP = 0.12
FIRST_BEAM = math.radians(20.0)
PERIOD = 0.12
ANGLES = ANGLE_MIN + INCREMENT * np.arange(BEAMS)
BEAM_TIMES = ((FIRST_BEAM - ANGLES) % (2.0 * math.pi)) / (2.0 * math.pi) * SWEEP

ROOM = np.array([(-2.6, -2.1), (3.7, -2.1), (3.7, 3.2), (-2.6, 3.2)])
BOX = np.array([(1.45, -1.3), (1.85, -1.2), (1.80, -0.95), (1.40, -1.05)])


def edges(corners):
    return np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)


def rectangle(length, width, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * (length / 2.0, width / 2.0)
    return local @ np.array([(c, s), (-s, c)])


def straight(x, y, yaw, speed=0.0, turn_rate=0.0):
    """Sensor pose as a function of time."""
    def pose(t):
        t = np.asarray(t, dtype=float)
        heading = yaw + turn_rate * t
        return np.stack((x + speed * t * math.cos(yaw), y + speed * t * math.sin(yaw), heading), -1)
    return pose


def scan_at(t, sensor, walls, mover, velocity, rng):
    """Ranges of one sweep; every beam is cast from where the sensor is at that moment."""
    when = t + BEAM_TIMES
    pose = sensor(when)
    direction = np.stack((np.cos(pose[:, 2] + ANGLES), np.sin(pose[:, 2] + ANGLES)), -1)
    segments = np.broadcast_to(walls, (BEAMS,) + walls.shape)
    if mover is not None:
        moved = edges(mover) + when[:, None, None, None] * np.asarray(velocity)
        segments = np.concatenate((segments, moved), axis=1)
    start = segments[:, :, 0] - pose[:, None, :2]
    along = segments[:, :, 1] - segments[:, :, 0]
    cross = direction[:, None, 0] * along[..., 1] - direction[:, None, 1] * along[..., 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = (start[..., 0] * along[..., 1] - start[..., 1] * along[..., 0]) / cross
        part = (start[..., 0] * direction[:, None, 1] - start[..., 1] * direction[:, None, 0]) / cross
    distance = np.where((part >= 0) & (part <= 1) & (distance > 0), distance, np.inf).min(axis=1)
    return (distance + rng.normal(0.0, 0.01, BEAMS)).astype(np.float32)


def simulate(sensor, mover=None, velocity=(0.0, 0.0), scans=40, seed=3):
    """Yields (stamp, ranges, sweep poses)."""
    rng = np.random.default_rng(seed)
    walls = np.concatenate((edges(ROOM), edges(BOX)))
    for k in range(scans):
        t = k * PERIOD
        yield t, scan_at(t, sensor, walls, mover, velocity, rng), \
            sensor(t + np.linspace(0.0, SWEEP, NUM_SWEEP_POSES))


def room_grid(yaw=0.0):
    """The room's walls as occupancy grid (data, width, height, resolution, origin)."""
    resolution, margin = 0.05, 0.5
    corner = ROOM.min(axis=0) - margin
    width, height = (np.ceil((np.ptp(ROOM, axis=0) + 2 * margin) / resolution)).astype(int)
    grid = np.zeros((height, width), dtype=np.int8)
    for a, b in edges(ROOM):
        for p in a + (b - a) * np.linspace(0.0, 1.0, 400)[:, None]:
            col, row = np.floor((p - corner) / resolution).astype(int)
            grid[row, col] = 100
    grid[0, :] = -1
    # The map frame is the room turned by yaw about its origin.
    c, s = math.cos(yaw), math.sin(yaw)
    origin = (c * corner[0] - s * corner[1], s * corner[0] + c * corner[1], yaw)
    return grid.ravel(), int(width), int(height), resolution, origin


def new_tracker():
    return FootprintTracker(sweep_first_beam=FIRST_BEAM)


def track_at(tracks, position, reach=0.35):
    """The confirmed, currently seen track nearest to a position."""
    seen = [t for t in tracks if t.is_confirmed and t.missed_frames == 0]
    near = [(np.hypot(*(t.x[:2] - position)), t) for t in seen]
    near = [n for n in near if n[0] < reach]
    return min(near, key=lambda n: n[0])[1] if near else None


DRIVING = straight(-0.6, -0.3, 0.25, speed=0.5, turn_rate=0.35)
CASES = {
    # mover outline at t = 0, velocity
    'approaching': (rectangle(0.30, 0.24, 0.5) + (2.9, 1.5), (-0.75, -0.35)),
    'receding': (rectangle(0.30, 0.24, 0.5) + (0.35, 0.35), (0.80, 0.45)),
    'crossing': (rectangle(0.45, 0.26, 1.7) + (2.45, -0.4), (-0.12, 0.85)),
}


class TestFootprintTracker(unittest.TestCase):
    def run_mover(self, name, use_map):
        mover, velocity = CASES[name]
        grid = WallMap(*room_grid()) if use_map else None
        tracker = new_tracker()
        found, errors, ids = 0, [], set()
        late = 0
        for t, ranges, poses in simulate(DRIVING, mover, velocity, scans=25):
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses, grid, (0.0, 0.0, 0.0))
            if t < 1.0:
                continue
            late += 1
            track = track_at(tracks, mover.mean(axis=0) + np.multiply(velocity, t + SWEEP / 2))
            if track is not None:
                found += 1
                ids.add(track.id)
                errors.append(np.hypot(*(track.x[2:] - velocity)))
        self.assertGreaterEqual(found, 0.9 * late, name)
        self.assertEqual(len(ids), 1, name)
        self.assertLess(np.median(errors), 0.08, name)
        self.assertLess(max(errors), 0.3, name)

    def test_movers_with_map(self):
        for name in CASES:
            with self.subTest(name):
                self.run_mover(name, use_map=True)

    def test_movers_without_map(self):
        for name in CASES:
            with self.subTest(name):
                self.run_mover(name, use_map=False)

    def test_standing_object_has_no_velocity_while_the_sensor_drives(self):
        tracker = new_tracker()
        grid = WallMap(*room_grid())
        seen = 0
        for t, ranges, poses in simulate(DRIVING):
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses, grid, (0.0, 0.0, 0.0))
            for track in tracks:
                self.assertEqual(tuple(track.x[2:]), (0.0, 0.0))
            seen += track_at(tracks, BOX.mean(axis=0)) is not None
        self.assertGreaterEqual(seen, 37)

    def test_map_removes_walls(self):
        pose_in_map = (0.0, 0.0, 0.4)
        grid = WallMap(*room_grid(yaw=0.4))
        with_map, without_map = new_tracker(), new_tracker()
        for t, ranges, poses in simulate(DRIVING, scans=10):
            tracks, _ = with_map.process(ranges, ANGLE_MIN, INCREMENT, t, poses, grid, pose_in_map)
            all_tracks, _ = without_map.process(ranges, ANGLE_MIN, INCREMENT, t, poses)
        self.assertEqual(len(tracks), 1)
        self.assertIsNotNone(track_at(tracks, BOX.mean(axis=0)))
        self.assertGreater(len(all_tracks), 1)

    def test_beam_times_are_corrected(self):
        spinning = straight(0.4, -0.2, 0.0, speed=0.8, turn_rate=2.0)
        t, ranges, poses = next(simulate(spinning))

        def distance_to_wall(tracker):
            _, clusters = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses)
            points = np.concatenate(clusters)
            low, high = ROOM.min(axis=0), ROOM.max(axis=0)
            return np.minimum(np.abs(points - low), np.abs(points - high)).min(axis=1)
        right = distance_to_wall(new_tracker())
        wrong = distance_to_wall(FootprintTracker(sweep_first_beam=FIRST_BEAM + 2.0))
        self.assertLess(np.percentile(right, 80), 0.03)
        self.assertGreater(np.percentile(wrong, 80), 0.1)

    def test_outline_and_box_enclose_the_object(self):
        tracker = new_tracker()
        grid = WallMap(*room_grid())
        for t, ranges, poses in simulate(DRIVING, scans=30):
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses, grid, (0.0, 0.0, 0.0))
        track = track_at(tracks, BOX.mean(axis=0))
        points = tracker.footprints[[f.id for f in tracker.footprints].index(track.id)].points
        length, width, yaw = track.shape_dims
        c, s = math.cos(yaw), math.sin(yaw)
        local = (points - track.x[:2]) @ np.array([(c, -s), (s, c)])
        self.assertTrue((np.abs(local) <= np.array((length, width)) / 2.0 + 1e-9).all())
        outline = np.array(track.polygon)
        np.testing.assert_allclose(outline.min(axis=0), points.min(axis=0))
        np.testing.assert_allclose(outline.max(axis=0), points.max(axis=0))

    def test_starts_over_when_time_goes_backwards(self):
        tracker = new_tracker()
        scans = list(simulate(DRIVING, scans=6))
        for t, ranges, poses in scans:
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses)
        self.assertTrue(any(track.is_confirmed for track in tracks))
        used = {track.id for track in tracks}
        t, ranges, poses = scans[0]
        tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses)
        self.assertFalse(any(track.is_confirmed for track in tracks))
        self.assertFalse(used & {track.id for track in tracks})

    def test_tracks_are_not_carried_across_a_gap_in_the_scans(self):
        mover, velocity = CASES['approaching']
        tracker = new_tracker()
        for t, ranges, poses in simulate(DRIVING, mover, velocity, scans=12):
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t, poses)
        self.assertTrue(any(np.hypot(*track.x[2:]) > 0.5 for track in tracks))
        used = {track.id for track in tracks}
        tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT, t + 3.0, poses)
        self.assertFalse(used & {track.id for track in tracks})
        self.assertTrue(all(tuple(track.x[2:]) == (0.0, 0.0) for track in tracks))

    def test_beam_spacing_may_vary_between_scans(self):
        mover, velocity = CASES['approaching']
        tracker = new_tracker()
        for k, (t, ranges, poses) in enumerate(simulate(DRIVING, mover, velocity, scans=12)):
            tracks, _ = tracker.process(ranges, ANGLE_MIN, INCREMENT * (1.0 + 1e-6 * k), t, poses)
        track = track_at(tracks, mover.mean(axis=0) + np.multiply(velocity, t + SWEEP / 2))
        self.assertLess(np.hypot(*(track.x[2:] - velocity)), 0.2)
        entered = {f.id: f.entered_free for f in tracker.footprints}
        self.assertGreater(entered[track.id], 0.35)

    def test_empty_scan(self):
        tracker = new_tracker()
        poses = np.zeros((NUM_SWEEP_POSES, 3))
        for k in range(3):
            tracks, clusters = tracker.process(np.full(BEAMS, np.inf), ANGLE_MIN, INCREMENT, k * PERIOD, poses)
            self.assertEqual((tracks, clusters), ([], []))


class CppTracker:
    """The C++ tracker behind the C interface."""

    def __init__(self, lib):
        double_p = ctypes.POINTER(ctypes.c_double)
        lib.footprint_create.restype = ctypes.c_void_p
        lib.footprint_create.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                         ctypes.c_double]
        lib.footprint_destroy.argtypes = [ctypes.c_void_p]
        lib.footprint_set_map.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
                                          ctypes.c_int, ctypes.c_double, double_p]
        lib.footprint_process.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                          ctypes.c_double, ctypes.c_double, ctypes.c_double, double_p,
                                          double_p, double_p, ctypes.c_int]
        lib.footprint_polygon.argtypes = [ctypes.c_void_p, ctypes.c_int, double_p, double_p, ctypes.c_int]
        self.lib = lib
        self.handle = lib.footprint_create(0.15, 8.0, 3, FIRST_BEAM)

    def close(self):
        self.lib.footprint_destroy(self.handle)

    @staticmethod
    def doubles(values):
        return np.ascontiguousarray(values, dtype=np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def set_map(self, data, width, height, resolution, origin):
        self.lib.footprint_set_map(self.handle, data.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                   width, height, resolution, self.doubles(origin))

    def process(self, ranges, stamp, poses, map_pose):
        rows = np.zeros((200, 11))
        n = self.lib.footprint_process(
            self.handle, ranges.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(ranges),
            ANGLE_MIN, INCREMENT, stamp, self.doubles(poses),
            None if map_pose is None else self.doubles(map_pose),
            rows.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(rows))
        return rows[:n]

    def polygon(self, index):
        x, y = np.zeros(500), np.zeros(500)
        n = self.lib.footprint_polygon(self.handle, index, self.doubles_out(x), self.doubles_out(y), 500)
        return np.column_stack((x[:n], y[:n]))

    @staticmethod
    def doubles_out(array):
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


class TestCppParity(unittest.TestCase):
    def test_same_tracks_as_python(self):
        lib = load_cpp_lib()
        if lib is None or not hasattr(lib, 'footprint_create'):
            self.skipTest('C++ library with the footprint tracker not found: build the package first')
        moving = 0
        for name, (mover, velocity) in CASES.items():
            for map_pose in (None, (0.0, 0.0, 0.4)):
                with self.subTest(name, map_pose=map_pose):
                    python, cpp = new_tracker(), CppTracker(lib)
                    self.addCleanup(cpp.close)
                    grid = room_grid(yaw=0.4)
                    cpp.set_map(*grid)
                    wall_map = WallMap(*grid)
                    for t, ranges, poses in simulate(DRIVING, mover, velocity, scans=30):
                        tracks, _ = python.process(ranges, ANGLE_MIN, INCREMENT, t, poses, wall_map, map_pose)
                        rows = cpp.process(ranges, t, poses, map_pose)
                        self.assertEqual(
                            [(k.id, k.age, k.missed_frames, k.is_confirmed) for k in tracks],
                            [(r[0], r[8], r[9], r[10]) for r in rows])
                        for index, (track, row) in enumerate(zip(tracks, rows)):
                            np.testing.assert_allclose(row[3:5], track.x[2:], atol=1e-6)
                            self.assertAlmostEqual(row[5] * row[6], track.shape_dims[0] * track.shape_dims[1],
                                                   places=6)
                            outline, expected = cpp.polygon(index), np.array(track.polygon)
                            np.testing.assert_allclose(outline.min(axis=0), expected.min(axis=0), atol=1e-6)
                            np.testing.assert_allclose(outline.max(axis=0), expected.max(axis=0), atol=1e-6)
                            moving += np.hypot(*track.x[2:]) > 0.2
        self.assertGreater(moving, 100)  # the comparison did include moving tracks


if __name__ == '__main__':
    unittest.main()
