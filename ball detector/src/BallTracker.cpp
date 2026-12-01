#include "BallTracker.h"
#include <algorithm>
#include <cmath>
#include <limits>

BallTracker::BallTracker(int max_lost_frames, float max_distance)
    : max_lost_frames_(max_lost_frames), max_distance_(max_distance) {}

float BallTracker::ballDistance(const BallDetector::Ball& a, const BallDetector::Ball& b) {
    return cv::norm(a.center - b.center);
}

void BallTracker::update(const std::vector<BallDetector::Ball>& detections) {
    // Increment lost frames for all tracked balls
    for (auto& tracked : tracked_balls_) {
        tracked.frames_lost++;
    }
    
    // Match detections to existing tracks
    std::vector<bool> detection_used(detections.size(), false);
    
    for (auto& tracked : tracked_balls_) {
        float best_dist = max_distance_;
        int best_idx = -1;
        
        for (size_t i = 0; i < detections.size(); ++i) {
            if (detection_used[i]) continue;
            
            float dist = ballDistance(tracked.ball, detections[i]);
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = static_cast<int>(i);
            }
        }
        
        if (best_idx >= 0) {
            // Update track
            detection_used[best_idx] = true;
            tracked.ball = detections[best_idx];
            tracked.frames_lost = 0;
            tracked.trajectory.push_back(tracked.ball.center);
            if (tracked.trajectory.size() > 30) {
                tracked.trajectory.pop_front();
            }
            
            // Confirm after a few frames
            if (tracked.trajectory.size() >= 5) {
                tracked.confirmed = true;
            }
        }
    }
    
    // Create new tracks for unmatched detections
    for (size_t i = 0; i < detections.size(); ++i) {
        if (!detection_used[i]) {
            TrackedBall new_track;
            new_track.id = next_id_++;
            new_track.ball = detections[i];
            new_track.trajectory.push_back(detections[i].center);
            new_track.frames_lost = 0;
            new_track.confirmed = false;
            tracked_balls_.push_back(new_track);
        }
    }
    
    // Remove lost tracks
    tracked_balls_.erase(
        std::remove_if(tracked_balls_.begin(), tracked_balls_.end(),
            [this](const TrackedBall& t) { return t.frames_lost > max_lost_frames_; }),
        tracked_balls_.end()
    );
}

BallTracker::TrackedBall* BallTracker::getLeftmostConfirmed() {
    TrackedBall* best = nullptr;
    float min_x = std::numeric_limits<float>::max();
    
    for (auto& tracked : tracked_balls_) {
        if (tracked.confirmed && tracked.ball.settled && tracked.ball.number != -1) {
            if (tracked.ball.center.x < min_x) {
                min_x = tracked.ball.center.x;
                best = &tracked;
            }
        }
    }
    
    return best;
}

void BallTracker::reset() {
    tracked_balls_.clear();
    next_id_ = 0;
}