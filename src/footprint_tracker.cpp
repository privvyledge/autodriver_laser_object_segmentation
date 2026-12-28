#include "autodriver_laser_object_segmentation/footprint_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numeric>

namespace autodriver_laser_object_segmentation
{

namespace
{

// The constants are described in footprint_tracker.py.
// Association and clustering
constexpr double GATE = 0.20;
constexpr double GATE_MOVING_EXTRA = 0.15;
constexpr int MAX_BEAM_GAP = 6;
constexpr double LINK_BASE = 0.10, LINK_SLOPE = 2.5, LINK_MAX = 0.35;
constexpr size_t MIN_NEW_POINTS = 2;
constexpr double MIN_OWNED_SHARE = 0.3;
constexpr size_t MIN_HITS = 4;
// Known walls
constexpr int OCCUPIED = 65;
constexpr double WALL_MARGIN = 0.12, WALL_SLOPE = 0.01;
// Free-space evidence
constexpr double LOOK_MIN = 0.3, LOOK_MAX = 2.5;
constexpr size_t LOOK_SCANS = 8;
constexpr double FREE_MARGIN = 0.15, FREE_SLOPE = 0.02;
// Footprint
constexpr double CELL = 0.04;
constexpr double POINT_MEMORY = 2.0;
constexpr double KEEP_STATIC = 1.0, KEEP_MOVING = 0.6;
constexpr double MIN_SIZE = 0.05;
// Motion
constexpr double EVIDENCE_DECAY = 0.7;
constexpr double FREE_EVIDENCE = 0.35;
constexpr double MAX_OCCUPIED_EVIDENCE = 0.3;
constexpr double HISTORY = 0.8;
constexpr double MIN_GAP = 0.2;
constexpr double REGISTRATION_GATE = 0.25;
constexpr double MAX_REGISTRATION_ERROR = 0.08;
constexpr double START_SPEED = 0.12, STOP_SPEED = 0.10;
constexpr int STOP_SCANS = 4;
constexpr size_t STEADY_MIN_GAPS = 3;
constexpr double STEADY_MIN_SHIFT = 0.25;
constexpr double STEADY_BASE = 0.05, STEADY_SLOPE = 0.15;

constexpr double TWO_PI = 2.0 * M_PI;

// Modulo with a result in [0, m).
int wrap(int a, int m)
{
    int r = a % m;
    return r < 0 ? r + m : r;
}

double wrap(double a, double m)
{
    double r = std::fmod(a, m);
    return r < 0.0 ? r + m : r;
}

double keep_time(bool moving)
{
    return moving ? KEEP_MOVING : KEEP_STATIC;
}

double median(std::vector<double> v)
{
    size_t half = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + half, v.end());
    if (v.size() % 2 == 1) return v[half];
    return 0.5 * (v[half] + *std::max_element(v.begin(), v.begin() + half));
}

Point2D mean(const std::vector<Point2D>& points)
{
    Point2D m{0.0, 0.0};
    for (const auto& p : points)
    {
        m.x += p.x;
        m.y += p.y;
    }
    return {m.x / points.size(), m.y / points.size()};
}

// Exact nearest-neighbour search. The points must outlive the tree.
class KdTree
{
public:
    explicit KdTree(const std::vector<Point2D>& points) : points_(points), order_(points.size())
    {
        std::iota(order_.begin(), order_.end(), 0);
        build(0, order_.size(), 0);
    }

    // Index of the nearest point closer than max_distance (-1: none) and its distance.
    std::pair<int, double> nearest(
        const Point2D& q, double max_distance = std::numeric_limits<double>::infinity()) const
    {
        int best = -1;
        double best_sq = max_distance * max_distance;
        search(q, 0, order_.size(), 0, best, best_sq);
        return {best, std::sqrt(best_sq)};
    }

private:
    static constexpr size_t LEAF = 8;

    static double along(const Point2D& p, int axis) { return axis == 0 ? p.x : p.y; }

    void build(size_t begin, size_t end, int axis)
    {
        if (end - begin <= LEAF) return;
        size_t mid = (begin + end) / 2;
        std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
            [&](int a, int b) { return along(points_[a], axis) < along(points_[b], axis); });
        build(begin, mid, 1 - axis);
        build(mid + 1, end, 1 - axis);
    }

    void check(const Point2D& q, int k, int& best, double& best_sq) const
    {
        double dx = points_[k].x - q.x, dy = points_[k].y - q.y;
        double sq = dx * dx + dy * dy;
        if (sq < best_sq)
        {
            best_sq = sq;
            best = k;
        }
    }

    void search(const Point2D& q, size_t begin, size_t end, int axis, int& best, double& best_sq) const
    {
        if (end - begin <= LEAF)
        {
            for (size_t i = begin; i < end; ++i) check(q, order_[i], best, best_sq);
            return;
        }
        size_t mid = (begin + end) / 2;
        double side = along(q, axis) - along(points_[order_[mid]], axis);
        check(q, order_[mid], best, best_sq);
        if (side < 0.0) search(q, begin, mid, 1 - axis, best, best_sq);
        else search(q, mid + 1, end, 1 - axis, best, best_sq);
        if (side * side < best_sq)
        {
            if (side < 0.0) search(q, mid + 1, end, 1 - axis, best, best_sq);
            else search(q, begin, mid, 1 - axis, best, best_sq);
        }
    }

    const std::vector<Point2D>& points_;
    std::vector<int> order_;
};

} // namespace

// ---------------------------------------------------------------------- walls
WallMap::WallMap(const std::vector<int8_t>& data, int width, int height, double resolution, const Pose2D& origin)
    : occupied_(data.size()), width_(width), height_(height), resolution_(resolution), origin_(origin)
{
    std::transform(data.begin(), data.end(), occupied_.begin(), [](int8_t v) { return v >= OCCUPIED; });
}

bool WallMap::near_wall(const Point2D& point, double limit) const
{
    double c = std::cos(origin_.yaw), s = std::sin(origin_.yaw);
    double dx = point.x - origin_.x, dy = point.y - origin_.y;
    int col = static_cast<int>(std::floor((c * dx + s * dy) / resolution_));
    int row = static_cast<int>(std::floor((-s * dx + c * dy) / resolution_));
    if (col < 0 || col >= width_ || row < 0 || row >= height_) return false;
    int reach = static_cast<int>(limit / resolution_);
    for (int r = std::max(0, row - reach); r <= std::min(height_ - 1, row + reach); ++r)
    {
        for (int k = std::max(0, col - reach); k <= std::min(width_ - 1, col + reach); ++k)
        {
            if (occupied_[static_cast<size_t>(r) * width_ + k]
                && std::sqrt(static_cast<double>((r - row) * (r - row) + (k - col) * (k - col))) * resolution_ < limit)
            {
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------- one scan
void FootprintTracker::reset()
{
    footprints_.clear();
    past_.clear();
    last_stamp_.reset();
}

std::pair<std::vector<Track>, std::vector<std::vector<Point2D>>> FootprintTracker::process(
    const std::vector<float>& ranges,
    double angle_min,
    double angle_increment,
    double stamp,
    const std::vector<Pose2D>& sweep_poses,
    const WallMap* wall_map,
    const Pose2D& map_pose)
{
    if (last_stamp_ && stamp < *last_stamp_) reset();
    double dt = last_stamp_ ? std::max(1e-3, stamp - *last_stamp_) : 0.0;
    last_stamp_ = stamp;

    // No track is carried on across a long gap in the scans.
    footprints_.erase(
        std::remove_if(footprints_.begin(), footprints_.end(),
                       [dt](const Footprint& f) { return dt > keep_time(f.moving); }),
        footprints_.end());

    Scan scan = project(ranges, angle_min, angle_increment, stamp, sweep_poses);
    find_free_space(scan);

    // Points on known walls are left out, unless earlier scans saw that place as empty.
    std::vector<int> candidates;
    double c = std::cos(map_pose.yaw), s = std::sin(map_pose.yaw);
    for (size_t i = 0; i < scan.points.size(); ++i)
    {
        const Point2D& p = scan.points[i];
        bool wall = wall_map && wall_map->near_wall(
            {c * p.x - s * p.y + map_pose.x, s * p.x + c * p.y + map_pose.y},
            WALL_MARGIN + WALL_SLOPE * scan.ranges[i]);
        if (!wall || scan.in_free[i]) candidates.push_back(static_cast<int>(i));
    }

    for (auto& f : footprints_)
    {
        if (!f.moving) continue;
        for (auto& p : f.points)
        {
            p.x += f.velocity.x * dt;
            p.y += f.velocity.y * dt;
        }
    }

    std::vector<int> owner = assign(scan, candidates);
    std::vector<std::vector<int>> fresh;
    for (const auto& members : cluster(scan, candidates))
    {
        std::map<int, int> counts;
        int owned = 0;
        for (int i : members)
        {
            if (owner[i] < 0) continue;
            ++counts[owner[i]];
            ++owned;
        }
        // A cluster partly explained by a track extends it, unless most of it is far.
        if (static_cast<double>(owned) / members.size() > MIN_OWNED_SHARE)
        {
            int main = std::max_element(counts.begin(), counts.end(),
                [](const auto& a, const auto& b) { return a.second < b.second; })->first;
            for (int i : members)
            {
                if (owner[i] < 0) owner[i] = main;
            }
        }
        std::vector<int> rest;
        for (int i : members)
        {
            if (owner[i] < 0) rest.push_back(i);
        }
        if (rest.size() >= MIN_NEW_POINTS) fresh.push_back(rest);
    }

    std::vector<std::vector<int>> mine(footprints_.size());
    for (size_t i = 0; i < owner.size(); ++i)
    {
        if (owner[i] >= 0) mine[owner[i]].push_back(static_cast<int>(i));
    }
    for (size_t k = 0; k < footprints_.size(); ++k)
    {
        update(footprints_[k], scan, mine[k]);
    }
    for (const auto& members : fresh)
    {
        Footprint f;
        f.id = next_track_id_++;
        for (int i : members) f.points.push_back(scan.points[i]);
        f.point_stamps.assign(members.size(), stamp);
        f.history.push_back({stamp, f.points});
        f.hits = members.size();
        f.last_seen = stamp;
        footprints_.push_back(std::move(f));
        mine.push_back(members);
    }

    PastScan past{stamp, scan.pose, angle_min, angle_increment, std::vector<double>(scan.beams_per_turn, 0.0)};
    for (size_t i = 0; i < scan.beams.size(); ++i)
    {
        past.ranges[scan.beams[i] % scan.beams_per_turn] = scan.ranges[i];
    }
    past_.push_back(std::move(past));
    while (stamp - past_.front().stamp > LOOK_MAX + 0.2) past_.pop_front();

    std::vector<Footprint> kept;
    std::vector<Track> tracks;
    std::vector<std::vector<Point2D>> clusters;
    for (size_t k = 0; k < footprints_.size(); ++k)
    {
        Footprint& f = footprints_[k];
        if (stamp - f.last_seen > keep_time(f.moving)) continue;
        tracks.push_back(to_track(f));
        if (!mine[k].empty())
        {
            clusters.emplace_back();
            for (int i : mine[k]) clusters.back().push_back(scan.points[i]);
        }
        kept.push_back(std::move(f));
    }
    footprints_ = std::move(kept);
    return {tracks, clusters};
}

FootprintTracker::Scan FootprintTracker::project(
    const std::vector<float>& ranges, double angle_min, double angle_increment,
    double stamp, const std::vector<Pose2D>& sweep_poses) const
{
    std::vector<Pose2D> poses = sweep_poses;
    for (size_t k = 1; k < poses.size(); ++k)
    {
        poses[k].yaw = poses[k - 1].yaw + std::remainder(poses[k].yaw - poses[k - 1].yaw, TWO_PI);
    }

    Scan scan;
    scan.stamp = stamp;
    scan.angle_min = angle_min;
    scan.angle_increment = angle_increment;
    scan.beams_per_turn = static_cast<int>(std::nearbyint(TWO_PI / angle_increment));
    scan.pose = poses[poses.size() / 2];
    for (size_t i = 0; i < ranges.size(); ++i)
    {
        double r = ranges[i];
        if (!std::isfinite(r) || r <= min_range || r >= max_range) continue;
        double angle = angle_min + angle_increment * i;
        double turn = wrap(sweep_first_beam - angle, TWO_PI) / TWO_PI * (poses.size() - 1);
        size_t k = std::min(static_cast<size_t>(turn), poses.size() - 2);
        double w = turn - k;
        const Pose2D& a = poses[k];
        const Pose2D& b = poses[k + 1];
        double yaw = a.yaw + w * (b.yaw - a.yaw) + angle;
        scan.points.push_back({a.x + w * (b.x - a.x) + r * std::cos(yaw),
                               a.y + w * (b.y - a.y) + r * std::sin(yaw)});
        scan.beams.push_back(static_cast<int>(i));
        scan.ranges.push_back(r);
    }
    return scan;
}

void FootprintTracker::find_free_space(Scan& scan) const
{
    size_t n = scan.points.size();
    std::vector<int> seen_through(n, 0), could_tell(n, 0);
    std::vector<const PastScan*> old;
    for (const auto& p : past_)
    {
        double age = scan.stamp - p.stamp;
        if (age >= LOOK_MIN && age <= LOOK_MAX) old.push_back(&p);
    }
    size_t stride = std::max<size_t>(1, old.size() / LOOK_SCANS);
    for (size_t j = 0; j < old.size(); j += stride)
    {
        const PastScan& past = *old[j];
        int beams_per_turn = static_cast<int>(past.ranges.size());
        for (size_t i = 0; i < n; ++i)
        {
            double dx = scan.points[i].x - past.pose.x, dy = scan.points[i].y - past.pose.y;
            double distance = std::hypot(dx, dy);
            int beam = static_cast<int>(std::nearbyint(
                (std::atan2(dy, dx) - past.pose.yaw - past.angle_min) / past.angle_increment));
            double nearest = std::numeric_limits<double>::infinity();
            for (int k = -1; k <= 1; ++k)
            {
                nearest = std::min(nearest, past.ranges[wrap(beam + k, beams_per_turn)]);
            }
            if (nearest <= 0.0) continue; // a beam without return tells nothing
            double margin = FREE_MARGIN + FREE_SLOPE * distance;
            seen_through[i] += nearest > distance + margin;
            // a point hidden behind something in the old scan: cannot tell
            could_tell[i] += nearest > distance - 0.5 * margin;
        }
    }
    scan.in_free.resize(n);
    scan.informed.resize(n);
    for (size_t i = 0; i < n; ++i)
    {
        scan.in_free[i] = seen_through[i] >= 2 && seen_through[i] >= 0.6 * std::max(could_tell[i], 1);
        scan.informed[i] = could_tell[i] >= 2;
    }
}

std::vector<std::vector<int>> FootprintTracker::cluster(
    const Scan& scan, const std::vector<int>& candidates) const
{
    int n = static_cast<int>(candidates.size());
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&parent](int a) {
        while (parent[a] != a)
        {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };
    for (int step = 1; step <= MAX_BEAM_GAP; ++step)
    {
        for (int a = 0; a < n; ++a)
        {
            int b = (a + step) % n;
            int i = candidates[a], j = candidates[b];
            int gap = wrap(scan.beams[j] - scan.beams[i], scan.beams_per_turn);
            if (gap <= 0 || gap > MAX_BEAM_GAP) continue;
            double limit = std::min(LINK_BASE + LINK_SLOPE * std::min(scan.ranges[i], scan.ranges[j])
                                    * scan.angle_increment * gap, LINK_MAX);
            if (std::hypot(scan.points[j].x - scan.points[i].x, scan.points[j].y - scan.points[i].y) < limit)
            {
                int root = find(b);
                parent[find(a)] = root;
            }
        }
    }
    std::map<int, std::vector<int>> groups; // ordered by root, as in Python: decides new track ids
    for (int a = 0; a < n; ++a) groups[find(a)].push_back(candidates[a]);
    std::vector<std::vector<int>> clusters;
    for (auto& group : groups) clusters.push_back(std::move(group.second));
    return clusters;
}

// Nearest footprint inside its gate for each candidate point, else -1.
std::vector<int> FootprintTracker::assign(const Scan& scan, const std::vector<int>& candidates) const
{
    std::vector<int> owner(scan.points.size(), -1);
    std::vector<Point2D> cloud;
    std::vector<int> index;
    for (size_t k = 0; k < footprints_.size(); ++k)
    {
        cloud.insert(cloud.end(), footprints_[k].points.begin(), footprints_[k].points.end());
        index.resize(cloud.size(), static_cast<int>(k));
    }
    KdTree tree(cloud);
    for (int i : candidates)
    {
        auto [near, distance] = tree.nearest(scan.points[i], GATE + GATE_MOVING_EXTRA);
        if (near < 0) continue;
        int k = index[near];
        if (distance < GATE + (footprints_[k].moving ? GATE_MOVING_EXTRA : 0.0)) owner[i] = k;
    }
    return owner;
}

void FootprintTracker::update(Footprint& f, const Scan& scan, const std::vector<int>& mine) const
{
    if (mine.size() < (f.moving ? 2u : 1u))
    {
        ++f.missed_frames;
        f.entered_free = std::max(0.0, f.entered_free - 0.1);
        return;
    }
    double stamp = scan.stamp;
    f.missed_frames = 0;
    ++f.age;
    f.hits += mine.size();
    f.last_seen = stamp;

    std::vector<Point2D> points;
    int informed = 0, in_free = 0;
    for (int i : mine)
    {
        points.push_back(scan.points[i]);
        informed += scan.informed[i];
        in_free += scan.informed[i] && scan.in_free[i];
    }
    if (informed >= std::max(1.0, 0.2 * mine.size()))
    {
        double share = static_cast<double>(in_free) / informed;
        f.entered_free = EVIDENCE_DECAY * f.entered_free + (1.0 - EVIDENCE_DECAY) * share;
        f.was_occupied = EVIDENCE_DECAY * f.was_occupied + (1.0 - EVIDENCE_DECAY) * (1.0 - share);
    }
    f.history.push_back({stamp, points});
    while (stamp - f.history.front().stamp > HISTORY) f.history.pop_front();

    // An object that did not enter known-free space can still be moving (it may drive away
    // from the lidar, through space it hides itself): then a steady shift is required, and
    // no evidence that its place was occupied before.
    bool entered = f.entered_free > FREE_EVIDENCE;
    bool steady = !f.moving && !entered && f.was_occupied < MAX_OCCUPIED_EVIDENCE;
    std::optional<Point2D> velocity;
    if ((f.moving || entered || steady) && f.history.size() >= 3 && points.size() >= (steady ? 3u : 2u))
    {
        velocity = estimate_velocity(f, steady);
    }

    bool was_moving = f.moving;
    if (!f.moving)
    {
        if (velocity && std::hypot(velocity->x, velocity->y) > START_SPEED)
        {
            f.moving = true;
            f.velocity = *velocity;
            f.slow_scans = 0;
        }
    }
    else if (velocity)
    {
        f.velocity = {0.5 * f.velocity.x + 0.5 * velocity->x, 0.5 * f.velocity.y + 0.5 * velocity->y};
        f.slow_scans = std::hypot(velocity->x, velocity->y) < STOP_SPEED ? f.slow_scans + 1 : 0;
        if (f.slow_scans >= STOP_SCANS) f.moving = false;
    }
    if (!f.moving) f.velocity = {0.0, 0.0};

    if (f.moving || was_moving)
    {
        // Moving: only the current view.
        f.points = points;
        f.point_stamps.assign(points.size(), stamp);
        return;
    }
    // Static: accumulate, newest point per cell.
    points.insert(points.end(), f.points.begin(), f.points.end());
    std::vector<double> stamps(mine.size(), stamp);
    stamps.insert(stamps.end(), f.point_stamps.begin(), f.point_stamps.end());
    std::map<std::pair<int, int>, size_t> cells;
    for (size_t i = 0; i < points.size(); ++i)
    {
        cells.emplace(std::make_pair(static_cast<int>(std::floor(points[i].x / CELL)),
                                     static_cast<int>(std::floor(points[i].y / CELL))), i);
    }
    f.points.clear();
    f.point_stamps.clear();
    for (const auto& cell : cells)
    {
        if (stamp - stamps[cell.second] >= POINT_MEMORY) continue;
        f.points.push_back(points[cell.second]);
        f.point_stamps.push_back(stamps[cell.second]);
    }
}

// ---------------------------------------------------------------------- motion
// Median velocity over the recent views, or nothing. steady: demand that they agree.
std::optional<Point2D> FootprintTracker::estimate_velocity(const Footprint& f, bool steady) const
{
    const View& current = f.history.back();
    std::vector<double> vx, vy;
    double farthest = 0.0;
    for (size_t h = 0; h + 1 < f.history.size(); ++h)
    {
        const View& earlier = f.history[h];
        double gap = current.stamp - earlier.stamp;
        if (gap < MIN_GAP) continue;
        Point2D guess{f.velocity.x * gap, f.velocity.y * gap};
        if (!f.moving)
        {
            Point2D now = mean(current.points), then = mean(earlier.points);
            guess = {now.x - then.x, now.y - then.y};
        }
        auto [shift, error] = register_points(earlier.points, current.points, guess, REGISTRATION_GATE);
        if (error < MAX_REGISTRATION_ERROR)
        {
            vx.push_back(shift.x / gap);
            vy.push_back(shift.y / gap);
            farthest = std::max(farthest, std::hypot(shift.x, shift.y));
        }
    }
    if (vx.empty()) return std::nullopt;
    Point2D velocity{median(vx), median(vy)};
    if (steady)
    {
        double spread = 0.0;
        for (size_t i = 0; i < vx.size(); ++i)
        {
            spread = std::max(spread, std::hypot(vx[i] - velocity.x, vy[i] - velocity.y));
        }
        if (vx.size() < STEADY_MIN_GAPS || farthest < STEADY_MIN_SHIFT
            || spread > STEADY_BASE + STEADY_SLOPE * std::hypot(velocity.x, velocity.y))
        {
            return std::nullopt;
        }
    }
    return velocity;
}

// Translation from reference to points (trimmed nearest-point search), mean error.
std::pair<Point2D, double> FootprintTracker::register_points(
    const std::vector<Point2D>& reference, const std::vector<Point2D>& points, Point2D shift, double gate)
{
    KdTree tree(reference);
    std::vector<int> nearest(points.size());
    std::vector<double> distance(points.size());
    auto search = [&]() {
        for (size_t i = 0; i < points.size(); ++i)
        {
            std::tie(nearest[i], distance[i]) = tree.nearest({points[i].x - shift.x, points[i].y - shift.y});
        }
    };
    for (int iteration = 0; iteration < 8; ++iteration)
    {
        search();
        double limit = std::max(gate, median(distance));
        Point2D move{0.0, 0.0};
        int used = 0;
        for (size_t i = 0; i < points.size(); ++i)
        {
            if (distance[i] > limit) continue;
            move.x += points[i].x - shift.x - reference[nearest[i]].x;
            move.y += points[i].y - shift.y - reference[nearest[i]].y;
            ++used;
        }
        move = {move.x / used, move.y / used};
        shift = {shift.x + move.x, shift.y + move.y};
        if (std::hypot(move.x, move.y) < 1e-3) break;
    }
    search();
    double error = 0.0;
    for (double d : distance) error += std::min(d, gate);
    return {shift, error / distance.size()};
}

// ---------------------------------------------------------------------- output
// The footprint as a Track: a box around it, its convex hull, and its velocity.
Track FootprintTracker::to_track(const Footprint& f) const
{
    Point2D centre;
    double length = 0.0, width = 0.0, yaw = 0.0;
    LaserObstacleDetectorCore::fit_obb(f.points, centre, length, width, yaw);
    Track track{};
    track.id = f.id;
    track.x = {centre.x, centre.y, f.velocity.x, f.velocity.y};
    track.shape_type = 1; // BOX
    track.shape_dims = {std::max(length, MIN_SIZE), std::max(width, MIN_SIZE), yaw};
    track.polygon = LaserObstacleDetectorCore::convex_hull_jarvis(f.points);
    track.age = f.age;
    track.missed_frames = f.missed_frames;
    track.is_confirmed = f.age >= min_track_age && f.hits >= MIN_HITS;
    return track;
}

} // namespace autodriver_laser_object_segmentation

// ---------------------------------------------------------------------- C interface
namespace
{

struct FootprintHandle
{
    autodriver_laser_object_segmentation::FootprintTracker tracker;
    std::unique_ptr<autodriver_laser_object_segmentation::WallMap> map;
    std::vector<autodriver_laser_object_segmentation::Track> tracks;
};

} // namespace

extern "C" {

void* footprint_create(double min_range, double max_range, int min_track_age,
                       double sweep_first_beam)
{
    auto* h = new FootprintHandle();
    h->tracker.min_range = min_range;
    h->tracker.max_range = max_range;
    h->tracker.min_track_age = static_cast<uint32_t>(min_track_age);
    h->tracker.sweep_first_beam = sweep_first_beam;
    return h;
}

void footprint_destroy(void* tracker)
{
    delete static_cast<FootprintHandle*>(tracker);
}

void footprint_set_map(void* tracker, const int8_t* data, int width, int height,
                       double resolution, const double* origin)
{
    std::vector<int8_t> cells(data, data + static_cast<size_t>(width) * height);
    static_cast<FootprintHandle*>(tracker)->map =
        std::make_unique<autodriver_laser_object_segmentation::WallMap>(
            cells, width, height, resolution,
            autodriver_laser_object_segmentation::Pose2D{origin[0], origin[1], origin[2]});
}

int footprint_process(void* tracker, const float* ranges, int n, double angle_min,
                      double angle_increment, double stamp, const double* sweep_poses,
                      const double* map_pose, double* tracks, int max_tracks)
{
    using autodriver_laser_object_segmentation::FootprintTracker;
    using autodriver_laser_object_segmentation::Pose2D;
    auto* h = static_cast<FootprintHandle*>(tracker);
    std::vector<Pose2D> poses;
    for (int k = 0; k < FootprintTracker::NUM_SWEEP_POSES; ++k)
    {
        poses.push_back({sweep_poses[3 * k], sweep_poses[3 * k + 1], sweep_poses[3 * k + 2]});
    }
    Pose2D in_map;
    if (map_pose) in_map = {map_pose[0], map_pose[1], map_pose[2]};
    h->tracks = h->tracker.process(std::vector<float>(ranges, ranges + n), angle_min, angle_increment,
                                   stamp, poses, map_pose ? h->map.get() : nullptr, in_map).first;
    int count = std::min(static_cast<int>(h->tracks.size()), max_tracks);
    for (int k = 0; k < count; ++k)
    {
        const auto& t = h->tracks[k];
        const double row[11] = {
            static_cast<double>(t.id), t.x[0], t.x[1], t.x[2], t.x[3],
            t.shape_dims[0], t.shape_dims[1], t.shape_dims[2],
            static_cast<double>(t.age), static_cast<double>(t.missed_frames),
            t.is_confirmed ? 1.0 : 0.0};
        std::copy(row, row + 11, tracks + 11 * k);
    }
    return static_cast<int>(h->tracks.size());
}

int footprint_polygon(void* tracker, int index, double* x, double* y, int max_points)
{
    const auto& polygon = static_cast<FootprintHandle*>(tracker)->tracks[index].polygon;
    int count = std::min(static_cast<int>(polygon.size()), max_points);
    for (int k = 0; k < count; ++k)
    {
        x[k] = polygon[k].x;
        y[k] = polygon[k].y;
    }
    return static_cast<int>(polygon.size());
}

}
