#pragma once

#include "BallDetector.h"
#include <vector>
#include <deque>

class BallTracker {
public:
    struct TrackedBall {
        int id;
        BallDetector::Ball ball;
        std::deque<cv::Point2f> trajectory;
        int frames_lost = 0;
        bool confirmed = false;
    };
    
    BallTracker(int max_lost_frames = 30, float max_distance = 50.0f);
    
    // Update tracker with new detections
    void update(const std::vector<BallDetector::Ball>& detections);
    
    // Get all tracked balls
    const std::vector<TrackedBall>& getTrackedBalls() const { return tracked_balls_; }
    
    // Get leftmost confirmed ball
    TrackedBall* getLeftmostConfirmed();
    
    // Reset tracker
    void reset();
    
private:
    std::vector<TrackedBall> tracked_balls_;
    int next_id_ = 0;
    int max_lost_frames_;
    float max_distance_;
    
    // Calculate distance between two balls
    float ballDistance(const BallDetector::Ball& a, const BallDetector::Ball& b);
};