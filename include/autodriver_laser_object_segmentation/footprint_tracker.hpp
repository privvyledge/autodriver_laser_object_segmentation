#ifndef AUTODRIVER_LASER_OBJECT_SEGMENTATION__FOOTPRINT_TRACKER_HPP_
#define AUTODRIVER_LASER_OBJECT_SEGMENTATION__FOOTPRINT_TRACKER_HPP_

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <utility>
#include <vector>

#include "autodriver_laser_object_segmentation/laser_obstacle_detector_core.hpp"

namespace autodriver_laser_object_segmentation
{

struct Pose2D
{
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
};

// Occupied cells of an occupancy grid, for removing known walls from the scan.
class WallMap
{
public:
    // data: row-major occupancy values (-1..100); origin: pose of cell (0, 0) in the map frame.
    WallMap(const std::vector<int8_t>& data, int width, int height, double resolution, const Pose2D& origin);

    // True if the point (map frame) is closer to a wall than limit, measured between cell centres.
    bool near_wall(const Point2D& point, double limit) const;

private:
    std::vector<uint8_t> occupied_;
    int width_;
    int height_;
    double resolution_;
    Pose2D origin_;
};

// Point-based obstacle tracker. Each track keeps the lidar points that belong to it (its
// footprint) in the tracking frame. An object counts as static until its points enter space
// that earlier scans saw as empty, or shift steadily while nothing contradicts the shift.
// Mirrors footprint_tracker.py, which documents the constants and each step. Keep in sync.
class FootprintTracker
{
public:
    // Sensor poses, evenly spaced from the start to the end of a sweep, that process() expects.
    static constexpr int NUM_SWEEP_POSES = 7;

    double min_range = 0.15;
    double max_range = 8.0;
    uint32_t min_track_age = 3;
    double sweep_first_beam = 0.0;  // rad, scan frame; the others follow clockwise

    // Forget all objects and past scans (new tracking frame, or time went backwards).
    void reset();

    // stamp: time of the first beam (s). sweep_poses: NUM_SWEEP_POSES sensor poses in the
    // tracking frame. wall_map (may be null), map_pose: known walls and the pose of the
    // tracking frame in the map. Returns the tracks and the points of this scan per track.
    std::pair<std::vector<Track>, std::vector<std::vector<Point2D>>> process(
        const std::vector<float>& ranges,
        double angle_min,
        double angle_increment,
        double stamp,
        const std::vector<Pose2D>& sweep_poses,
        const WallMap* wall_map = nullptr,
        const Pose2D& map_pose = {}
    );

private:
    struct View
    {
        double stamp;
        std::vector<Point2D> points;
    };

    struct Footprint
    {
        uint32_t id;
        std::vector<Point2D> points;
        std::vector<double> point_stamps;
        Point2D velocity{0.0, 0.0};
        bool moving = false;
        double entered_free = 0.0;   // evidence: points in space seen empty before
        double was_occupied = 0.0;   // evidence: points where something already was
        std::deque<View> history;
        int slow_scans = 0;
        uint32_t age = 1;
        uint32_t missed_frames = 0;
        size_t hits = 0;
        double last_seen = 0.0;
    };

    struct PastScan
    {
        double stamp;
        Pose2D pose;
        double angle_min;
        double angle_increment;
        std::vector<double> ranges;  // per beam of a full turn, 0 = no return
    };

    // Valid beams of one scan, in beam order.
    struct Scan
    {
        double stamp;
        double angle_min;
        double angle_increment;
        int beams_per_turn;
        Pose2D pose;                 // mid-sweep
        std::vector<Point2D> points; // tracking frame, corrected for sensor motion
        std::vector<int> beams;
        std::vector<double> ranges;
        std::vector<uint8_t> in_free;   // seen as empty by earlier scans
        std::vector<uint8_t> informed;  // enough earlier scans could tell
    };

    Scan project(const std::vector<float>& ranges, double angle_min, double angle_increment,
                 double stamp, const std::vector<Pose2D>& sweep_poses) const;
    void find_free_space(Scan& scan) const;
    std::vector<std::vector<int>> cluster(const Scan& scan, const std::vector<int>& candidates) const;
    std::vector<int> assign(const Scan& scan, const std::vector<int>& candidates) const;
    void update(Footprint& f, const Scan& scan, const std::vector<int>& mine) const;
    std::optional<Point2D> estimate_velocity(const Footprint& f, bool steady) const;
    static std::pair<Point2D, double> register_points(
        const std::vector<Point2D>& reference, const std::vector<Point2D>& points,
        Point2D shift, double gate);
    Track to_track(const Footprint& f) const;

    std::vector<Footprint> footprints_;
    std::deque<PastScan> past_;
    std::optional<double> last_stamp_;
    uint32_t next_track_id_ = 1;
};

} // namespace autodriver_laser_object_segmentation

extern "C" {
    // C interface of the tracker, for comparing it with the Python version.
    void* footprint_create(double min_range, double max_range, int min_track_age,
                           double sweep_first_beam);
    void footprint_destroy(void* tracker);
    // origin: x, y, yaw. The grid is kept until the next call.
    void footprint_set_map(void* tracker, const int8_t* data, int width, int height,
                           double resolution, const double* origin);
    // sweep_poses: 7 * (x, y, yaw); map_pose: (x, y, yaw) or null (no map).
    // Fills up to max_tracks rows of 11 values (id, x, y, vx, vy, length, width, yaw, age,
    // missed_frames, is_confirmed) and returns the number of tracks.
    int footprint_process(void* tracker, const float* ranges, int n, double angle_min,
                          double angle_increment, double stamp, const double* sweep_poses,
                          const double* map_pose, double* tracks, int max_tracks);
    // Outline of track number index of the last scan; returns its number of points.
    int footprint_polygon(void* tracker, int index, double* x, double* y, int max_points);
}

#endif // AUTODRIVER_LASER_OBJECT_SEGMENTATION__FOOTPRINT_TRACKER_HPP_
