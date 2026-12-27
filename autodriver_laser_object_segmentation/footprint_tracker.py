"""
Point-based obstacle tracker ("footprint" tracker). ROS-independent.

Instead of fitting a shape to every cluster and tracking the shape's centre, each track keeps
the lidar points that belong to it (its footprint) in the tracking frame, and new points are
assigned to the nearest footprint. An object counts as static until there is evidence that it
moves: its points enter space that earlier scans saw as empty, or they shift steadily while
nothing contradicts the shift. Only then is a velocity estimated, by registering its recent
points against each other.

Mirrored in C++ by src/footprint_tracker.cpp. Keep the two in sync.
"""
import math
from collections import deque

import numpy as np
import scipy.ndimage
from scipy.spatial import cKDTree

from autodriver_laser_object_segmentation.laser_obstacle_detector_core import (
    LaserObstacleDetectorCore,
    Track,
)

# Number of sensor poses, evenly spaced from the start to the end of a sweep, that
# process() expects. The middle one is used as "the" pose of the scan.
NUM_SWEEP_POSES = 7

BOX = 1  # Track.shape_type


class WallMap:
    """Occupied cells of an occupancy grid, for removing known walls from the scan."""
    OCCUPIED = 65  # occupancy value from which a cell is a wall

    def __init__(self, data, width, height, resolution, origin):
        """data: row-major occupancy values (-1..100); origin: (x, y, yaw) of cell (0, 0)."""
        occupied = np.asarray(data).reshape(height, width) >= self.OCCUPIED
        self.resolution = float(resolution)
        self.origin = origin
        if occupied.any():
            # distances between cell centres
            self.distance = scipy.ndimage.distance_transform_edt(~occupied) * self.resolution
        else:
            self.distance = np.full((height, width), np.inf)

    def near_wall(self, points, limits):
        """True for each point (map frame) closer to a wall than its limit."""
        c, s = math.cos(self.origin[2]), math.sin(self.origin[2])
        dx, dy = points[:, 0] - self.origin[0], points[:, 1] - self.origin[1]
        col = np.floor((c * dx + s * dy) / self.resolution).astype(int)
        row = np.floor((-s * dx + c * dy) / self.resolution).astype(int)
        height, width = self.distance.shape
        inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
        near = np.zeros(len(points), dtype=bool)
        near[inside] = self.distance[row[inside], col[inside]] < limits[inside]
        return near


class Footprint:
    """State of one tracked object."""

    def __init__(self, track_id, points, stamp):
        self.id = track_id
        self.points = points.copy()                   # tracking frame
        self.point_stamps = np.full(len(points), stamp)
        self.velocity = np.zeros(2)
        self.moving = False
        self.entered_free = 0.0                       # evidence: points in space seen empty before
        self.was_occupied = 0.0                       # evidence: points where something already was
        self.history = deque([(stamp, points.copy())])
        self.slow_scans = 0
        self.age = 1
        self.missed_frames = 0
        self.hits = len(points)
        self.last_seen = stamp


class FootprintTracker:
    # --- association and clustering ---
    GATE = 0.20                 # m, point to footprint
    GATE_MOVING_EXTRA = 0.15    # m, added for moving tracks
    MAX_BEAM_GAP = 6            # beams that may be missing inside one cluster
    LINK_BASE, LINK_SLOPE, LINK_MAX = 0.10, 2.5, 0.35   # m, -, m
    MIN_NEW_POINTS = 2          # points needed to start a track
    MIN_OWNED_SHARE = 0.3       # share of a cluster a track must explain to absorb the rest
    MIN_HITS = 4                # total points before a track can be confirmed
    # --- known walls ---
    WALL_MARGIN, WALL_SLOPE = 0.12, 0.01   # m, m per m of range
    # --- free-space evidence ---
    LOOK_MIN, LOOK_MAX = 0.3, 2.5          # s, age of the past scans that are asked
    LOOK_SCANS = 8                         # about this many of them
    FREE_MARGIN, FREE_SLOPE = 0.15, 0.02   # m, m per m of range
    # --- footprint ---
    CELL = 0.04                 # m, one point is kept per cell
    POINT_MEMORY = 2.0          # s, points of static objects not seen again are dropped
    KEEP_STATIC, KEEP_MOVING = 1.0, 0.6    # s, tracks not seen for longer are dropped
    MIN_SIZE = 0.05             # m, smallest published box side
    # --- motion ---
    EVIDENCE_DECAY = 0.7
    FREE_EVIDENCE = 0.35        # above: the object entered free space
    MAX_OCCUPIED_EVIDENCE = 0.3
    HISTORY = 0.8               # s
    MIN_GAP = 0.2               # s, shortest time between two views that are compared
    REGISTRATION_GATE = 0.25    # m
    MAX_REGISTRATION_ERROR = 0.08          # m
    START_SPEED, STOP_SPEED = 0.12, 0.10   # m/s
    STOP_SCANS = 4
    STEADY_MIN_GAPS, STEADY_MIN_SHIFT = 3, 0.25    # -, m
    STEADY_BASE, STEADY_SLOPE = 0.05, 0.15         # m/s, -

    def __init__(self, min_range=0.15, max_range=8.0, min_track_age=3, sweep_first_beam=0.0):
        """
        sweep_first_beam: angle (rad, scan frame) of the first beam; the others follow
            clockwise, evenly over the sweep.
        """
        self.min_range = min_range
        self.max_range = max_range
        self.min_track_age = min_track_age
        self.sweep_first_beam = sweep_first_beam
        self.next_track_id = 1
        self.reset()

    def reset(self):
        """Forget all objects and past scans (new tracking frame, or time went backwards)."""
        self.footprints = []
        self.past = deque()         # (stamp, mid-sweep pose, range per beam, beam geometry)
        self.last_stamp = None

    def process(self, ranges, angle_min, angle_increment, stamp, sweep_poses,
                wall_map=None, map_pose=None):
        """
        Track the objects of one scan.

        stamp: time of the first beam (s).
        sweep_poses: NUM_SWEEP_POSES sensor poses (x, y, yaw) in the tracking frame, evenly
            spaced from the first to the last beam.
        wall_map, map_pose: optional WallMap and the pose of the tracking frame in it.
        Returns (tracks, clusters): Track objects, and the points of this scan per track.
        """
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.reset()
        # (angle_min, angle_increment, beams per turn) of this scan
        self.beams = (angle_min, angle_increment, int(round(2.0 * math.pi / angle_increment)))
        points, beams, ranges, pose = self.project(
            ranges, sweep_poses)
        near_wall = np.zeros(len(points), dtype=bool)
        if wall_map is not None and map_pose is not None:
            c, s = math.cos(map_pose[2]), math.sin(map_pose[2])
            in_map = np.column_stack((c * points[:, 0] - s * points[:, 1] + map_pose[0],
                                      s * points[:, 0] + c * points[:, 1] + map_pose[1]))
            near_wall = wall_map.near_wall(in_map, self.WALL_MARGIN + self.WALL_SLOPE * ranges)
        owner = self.step(stamp, points, beams, ranges, pose, near_wall)
        clusters = [points[owner == k] for k in range(len(self.footprints))]
        return ([self.to_track(f) for f in self.footprints],
                [c for c in clusters if len(c)])

    # ------------------------------------------------------------------ input
    def project(self, ranges, sweep_poses):
        """Points of the valid beams in the tracking frame, corrected for sensor motion."""
        ranges = np.asarray(ranges, dtype=float)
        angle_min, angle_increment, _ = self.beams
        beams = np.where(np.isfinite(ranges) & (ranges > self.min_range)
                         & (ranges < self.max_range))[0]
        ranges = ranges[beams]
        angles = angle_min + angle_increment * beams
        poses = np.array(sweep_poses, dtype=float)
        poses[:, 2] = np.unwrap(poses[:, 2])
        turn = ((self.sweep_first_beam - angles) % (2.0 * math.pi)) / (2.0 * math.pi)
        knots = np.linspace(0.0, 1.0, len(poses))
        x, y, yaw = (np.interp(turn, knots, poses[:, k]) for k in range(3))
        yaw = yaw + angles
        points = np.column_stack((x + ranges * np.cos(yaw), y + ranges * np.sin(yaw)))
        return points, beams, ranges, tuple(poses[len(poses) // 2])

    # ------------------------------------------------------------------ evidence
    def free_space_votes(self, points, stamp):
        """Per point: past scans that saw through it, and past scans that could tell."""
        seen_through = np.zeros(len(points), dtype=int)
        could_tell = np.zeros(len(points), dtype=int)
        old = [p for p in self.past if self.LOOK_MIN <= stamp - p[0] <= self.LOOK_MAX]
        for _, (x, y, yaw), scan, (angle_min, angle_increment, per_turn) in old[::max(1, len(old) // self.LOOK_SCANS)]:
            dx, dy = points[:, 0] - x, points[:, 1] - y
            distance = np.hypot(dx, dy)
            beam = np.round((np.arctan2(dy, dx) - yaw - angle_min) / angle_increment).astype(int)
            around = np.stack([scan[(beam + k) % per_turn] for k in (-1, 0, 1)])
            valid = (around > 0).all(axis=0)
            nearest = around.min(axis=0)
            margin = self.FREE_MARGIN + self.FREE_SLOPE * distance
            seen_through += valid & (nearest > distance + margin)
            # a point hidden behind something in the old scan: cannot tell
            could_tell += valid & (nearest > distance - 0.5 * margin)
        return seen_through, could_tell

    def cluster(self, points, beams, ranges):
        """Index arrays of points linked by distance, across up to MAX_BEAM_GAP - 1 lost beams."""
        n = len(points)
        if n == 0:
            return []
        _, angle_increment, per_turn = self.beams
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for step in range(1, self.MAX_BEAM_GAP + 1):
            other = (np.arange(n) + step) % n
            gap = (beams[other] - beams) % per_turn
            distance = np.hypot(*(points[other] - points).T)
            limit = np.minimum(
                self.LINK_BASE + self.LINK_SLOPE * np.minimum(ranges, ranges[other])
                * angle_increment * gap, self.LINK_MAX)
            for a in np.where((gap > 0) & (gap <= self.MAX_BEAM_GAP) & (distance < limit))[0]:
                root = find(other[a])
                parent[find(a)] = root
        label = np.array([find(a) for a in range(n)])
        return [np.where(label == root)[0] for root in np.unique(label)]

    # ------------------------------------------------------------------ one scan
    def step(self, stamp, points, beams, ranges, pose, near_wall):
        """Advance all footprints by one scan. Returns the footprint index of each point, or -1."""
        dt = 0.0 if self.last_stamp is None else max(1e-3, stamp - self.last_stamp)
        self.last_stamp = stamp
        # No track is carried on across a long gap in the scans.
        self.footprints = [f for f in self.footprints if dt <= self.keep_time(f)]
        seen_through, could_tell = self.free_space_votes(points, stamp)
        in_free = (seen_through >= 2) & (seen_through >= 0.6 * np.maximum(could_tell, 1))
        informed = could_tell >= 2
        candidates = np.where(~near_wall | in_free)[0]

        for f in self.footprints:
            if f.moving:
                f.points = f.points + f.velocity * dt

        owner = self.assign(points, candidates)
        new = []
        for cluster in self.cluster(points[candidates], beams[candidates], ranges[candidates]):
            cluster = candidates[cluster]
            owners = owner[cluster]
            owned = owners >= 0
            if owned.any():
                # a cluster partly explained by a track extends it, unless most of it is far
                if owned.mean() > self.MIN_OWNED_SHARE:
                    ids, counts = np.unique(owners[owned], return_counts=True)
                    owner[cluster[~owned]] = ids[np.argmax(counts)]
                cluster = cluster[owner[cluster] < 0]
            if len(cluster) >= self.MIN_NEW_POINTS:
                new.append(cluster)

        for k, f in enumerate(self.footprints):
            mine = owner == k
            self.update(f, points[mine], in_free[mine], informed[mine], stamp)
        for cluster in new:
            owner[cluster] = len(self.footprints)
            self.footprints.append(Footprint(self.next_track_id, points[cluster], stamp))
            self.next_track_id += 1

        scan = np.zeros(self.beams[2])
        scan[beams % self.beams[2]] = ranges
        self.past.append((stamp, pose, scan, self.beams))
        while stamp - self.past[0][0] > self.LOOK_MAX + 0.2:
            self.past.popleft()

        keep = [stamp - f.last_seen <= self.keep_time(f) for f in self.footprints]
        new_index = np.append(np.where(keep, np.cumsum(keep) - 1, -1), -1).astype(int)
        self.footprints = [f for f, k in zip(self.footprints, keep) if k]
        return new_index[owner]

    def keep_time(self, f):
        return self.KEEP_MOVING if f.moving else self.KEEP_STATIC

    def assign(self, points, candidates):
        """Nearest footprint inside its gate for each candidate point, else -1."""
        owner = np.full(len(points), -1)
        if not self.footprints or len(candidates) == 0:
            return owner
        cloud = np.concatenate([f.points for f in self.footprints])
        index = np.repeat(np.arange(len(self.footprints)),
                          [len(f.points) for f in self.footprints])
        gates = np.array([self.GATE + (self.GATE_MOVING_EXTRA if f.moving else 0.0)
                          for f in self.footprints])
        distance, k = cKDTree(cloud).query(
            points[candidates], distance_upper_bound=self.GATE + self.GATE_MOVING_EXTRA)
        found = np.where(np.isfinite(distance))[0]
        found = found[distance[found] < gates[index[k[found]]]]
        owner[candidates[found]] = index[k[found]]
        return owner

    def update(self, f, points, in_free, informed, stamp):
        if len(points) < (2 if f.moving else 1):
            f.missed_frames += 1
            f.entered_free = max(0.0, f.entered_free - 0.1)
            return
        f.missed_frames = 0
        f.age += 1
        f.hits += len(points)
        f.last_seen = stamp
        if informed.sum() >= max(1, 0.2 * len(points)):
            share = in_free[informed].mean()
            a = self.EVIDENCE_DECAY
            f.entered_free = a * f.entered_free + (1.0 - a) * share
            f.was_occupied = a * f.was_occupied + (1.0 - a) * (1.0 - share)
        f.history.append((stamp, points.copy()))
        while stamp - f.history[0][0] > self.HISTORY:
            f.history.popleft()

        # An object that did not enter known-free space can still be moving (it may drive away
        # from the lidar, through space it hides itself): then a steady shift is required, and
        # no evidence that its place was occupied before.
        entered = f.entered_free > self.FREE_EVIDENCE
        steady = not f.moving and not entered and f.was_occupied < self.MAX_OCCUPIED_EVIDENCE
        velocity = None
        if (f.moving or entered or steady) and len(f.history) >= 3 \
                and len(points) >= (3 if steady else 2):
            velocity = self.estimate_velocity(f, steady)

        was_moving = f.moving
        if not f.moving:
            if velocity is not None and np.hypot(*velocity) > self.START_SPEED:
                f.moving = True
                f.velocity = velocity
                f.slow_scans = 0
        elif velocity is not None:
            f.velocity = 0.5 * f.velocity + 0.5 * velocity
            f.slow_scans = f.slow_scans + 1 if np.hypot(*velocity) < self.STOP_SPEED else 0
            if f.slow_scans >= self.STOP_SCANS:
                f.moving = False
        if not f.moving:
            f.velocity = np.zeros(2)

        if f.moving or was_moving:
            # moving: only the current view
            f.points = points.copy()
            f.point_stamps = np.full(len(points), stamp)
        else:
            # static: accumulate, newest point per cell
            cloud = np.concatenate((points, f.points))
            stamps = np.concatenate((np.full(len(points), stamp), f.point_stamps))
            _, first = np.unique(np.floor(cloud / self.CELL).astype(int), axis=0,
                                 return_index=True)
            first = first[stamp - stamps[first] < self.POINT_MEMORY]
            f.points, f.point_stamps = cloud[first], stamps[first]

    # ------------------------------------------------------------------ motion
    def estimate_velocity(self, f, steady):
        """Median velocity over the recent views, or None. steady: demand that they agree."""
        now, current = f.history[-1]
        estimates = []
        farthest = 0.0
        for then, earlier in list(f.history)[:-1]:
            gap = now - then
            if gap < self.MIN_GAP:
                continue
            guess = f.velocity * gap if f.moving else current.mean(axis=0) - earlier.mean(axis=0)
            shift, error = self.register(earlier, current, guess, self.REGISTRATION_GATE)
            if error < self.MAX_REGISTRATION_ERROR:
                estimates.append(shift / gap)
                farthest = max(farthest, np.hypot(*shift))
        if not estimates:
            return None
        velocity = np.median(estimates, axis=0)
        if steady:
            spread = np.hypot(*(np.array(estimates) - velocity).T).max()
            if len(estimates) < self.STEADY_MIN_GAPS or farthest < self.STEADY_MIN_SHIFT \
                    or spread > self.STEADY_BASE + self.STEADY_SLOPE * np.hypot(*velocity):
                return None
        return velocity

    @staticmethod
    def register(reference, points, shift, gate):
        """Translation from reference to points (trimmed nearest-point search), mean error."""
        shift = np.array(shift, dtype=float)
        tree = cKDTree(reference)
        for _ in range(8):
            distance, k = tree.query(points - shift)
            use = distance <= max(gate, np.median(distance))
            move = (points[use] - shift - reference[k[use]]).mean(axis=0)
            shift += move
            if np.hypot(*move) < 1e-3:
                break
        distance, _ = tree.query(points - shift)
        return shift, float(np.mean(np.minimum(distance, gate)))

    # ------------------------------------------------------------------ output
    def to_track(self, f):
        """The footprint as a Track: a box around it, its convex hull, and its velocity."""
        centre, size, yaw = LaserObstacleDetectorCore.fit_obb(f.points)
        size = np.maximum(size, self.MIN_SIZE)
        hull = LaserObstacleDetectorCore.convex_hull_jarvis(f.points)
        track = Track(f.id, centre, BOX, [float(size[0]), float(size[1]), float(yaw)],
                      [[float(x), float(y)] for x, y in hull], dt=0.0)
        track.x = np.array([centre[0], centre[1], f.velocity[0], f.velocity[1]])
        track.age = f.age
        track.missed_frames = f.missed_frames
        track.is_confirmed = f.age >= self.min_track_age and f.hits >= self.MIN_HITS
        return track
