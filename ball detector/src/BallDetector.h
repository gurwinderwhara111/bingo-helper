#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

struct Ball {
    cv::Point2f center;
    float radius;
    int number = -1;
    float confidence = 0.0f;
    bool settled = false;
    int frames_stationary = 0;
    cv::Rect roi;
};

struct DetectionConfig {
    // Ball detection parameters
    int min_radius = 15;
    int max_radius = 50;
    double dp = 1.2;
    double min_dist = 30;
    double param1 = 100;
    double param2 = 30;
    
    // Settlement detection
    int settle_frames_threshold = 10;
    float max_movement_for_settle = 3.0f;
    
    // ROI for scanning (leftmost area)
    float left_scan_ratio = 0.3f;  // Scan left 30% of frame
    
    // Number recognition
    cv::Size number_roi_size = cv::Size(64, 64);
    float number_confidence_threshold = 0.6f;
};

class BallDetector {
public:
    BallDetector(const DetectionConfig& config = DetectionConfig());
    
    // Process a single frame
    std::vector<Ball> processFrame(const cv::Mat& frame);
    
    // Get the leftmost settled ball
    Ball* getLeftmostSettledBall();
    
    // Get all detected balls
    const std::vector<Ball>& getBalls() const { return balls_; }
    
    // Reset tracker
    void reset();
    
    // Set video properties for coordinate normalization
    void setVideoSize(int width, int height);

private:
    DetectionConfig config_;
    std::vector<Ball> balls_;
    std::vector<Ball> prev_balls_;
    cv::Size video_size_;
    int frame_count_ = 0;
    
    // Detect balls using Hough Circle Transform
    std::vector<cv::Vec3f> detectCircles(const cv::Mat& gray);
    
    // Match current detections with previous frame
    void matchBalls(const std::vector<cv::Vec3f>& circles);
    
    // Update ball settlement status
    void updateSettlement();
    
    // Extract ball ROI for number recognition
    cv::Mat extractBallROI(const cv::Mat& frame, const Ball& ball);
    
    // Preprocess frame for better detection
    cv::Mat preprocessFrame(const cv::Mat& frame);
};