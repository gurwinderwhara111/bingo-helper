#include "BallDetector.h"
#include "NumberRecognizer.h"
#include <algorithm>
#include <cmath>

BallDetector::BallDetector(const DetectionConfig& config) : config_(config) {}

void BallDetector::setVideoSize(int width, int height) {
    video_size_ = cv::Size(width, height);
}

cv::Mat BallDetector::preprocessFrame(const cv::Mat& frame) {
    cv::Mat gray, blurred, enhanced;
    
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = frame.clone();
    }
    
    // Apply CLAHE for better contrast
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(gray, enhanced);
    
    // Gaussian blur to reduce noise
    cv::GaussianBlur(enhanced, blurred, cv::Size(9, 9), 2, 2);
    
    return blurred;
}

std::vector<cv::Vec3f> BallDetector::detectCircles(const cv::Mat& gray) {
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(gray, circles, cv::HOUGH_GRADIENT, config_.dp,
                     config_.min_dist, config_.param1, config_.param2,
                     config_.min_radius, config_.max_radius);
    return circles;
}

void BallDetector::matchBalls(const std::vector<cv::Vec3f>& circles) {
    prev_balls_ = balls_;
    balls_.clear();
    
    for (const auto& c : circles) {
        Ball ball;
        ball.center = cv::Point2f(c[0], c[1]);
        ball.radius = c[2];
        ball.roi = cv::Rect(
            static_cast<int>(ball.center.x - ball.radius),
            static_cast<int>(ball.center.y - ball.radius),
            static_cast<int>(ball.radius * 2),
            static_cast<int>(ball.radius * 2)
        );
        
        // Clip ROI to frame boundaries
        if (video_size_.width > 0 && video_size_.height > 0) {
            ball.roi &= cv::Rect(0, 0, video_size_.width, video_size_.height);
        }
        
        balls_.push_back(ball);
    }
    
    // Match with previous frame for tracking
    for (auto& ball : balls_) {
        float min_dist = FLT_MAX;
        int best_match = -1;
        
        for (size_t i = 0; i < prev_balls_.size(); ++i) {
            float dist = cv::norm(ball.center - prev_balls_[i].center);
            if (dist < min_dist && dist < config_.max_movement_for_settle * 5) {
                min_dist = dist;
                best_match = static_cast<int>(i);
            }
        }
        
        if (best_match >= 0) {
            ball.number = prev_balls_[best_match].number;
            ball.confidence = prev_balls_[best_match].confidence;
            ball.frames_stationary = prev_balls_[best_match].frames_stationary;
            ball.settled = prev_balls_[best_match].settled;
        }
    }
    
    updateSettlement();
}

void BallDetector::updateSettlement() {
    for (auto& ball : balls_) {
        bool moved = true;
        
        for (const auto& prev : prev_balls_) {
            float dist = cv::norm(ball.center - prev.center);
            if (dist < config_.max_movement_for_settle) {
                moved = false;
                break;
            }
        }
        
        if (!moved) {
            ball.frames_stationary++;
            if (ball.frames_stationary >= config_.settle_frames_threshold) {
                ball.settled = true;
            }
        } else {
            ball.frames_stationary = 0;
            ball.settled = false;
        }
    }
}

cv::Mat BallDetector::extractBallROI(const cv::Mat& frame, const Ball& ball) {
    cv::Mat roi = frame(ball.roi);
    cv::Mat resized;
    cv::resize(roi, resized, config_.number_roi_size);
    return resized;
}

std::vector<Ball> BallDetector::processFrame(const cv::Mat& frame) {
    frame_count_++;
    
    cv::Mat processed = preprocessFrame(frame);
    std::vector<cv::Vec3f> circles = detectCircles(processed);
    
    matchBalls(circles);
    
    // Recognize numbers on settled balls
    static NumberRecognizer recognizer;
    for (auto& ball : balls_) {
        if (ball.settled && ball.number == -1) {
            cv::Mat ball_roi = extractBallROI(frame, ball);
            ball.number = recognizer.recognizeNumber(ball_roi, ball.confidence);
        }
    }
    
    // Sort by X position (leftmost first)
    std::sort(balls_.begin(), balls_.end(), 
              [](const Ball& a, const Ball& b) { return a.center.x < b.center.x; });
    
    return balls_;
}

Ball* BallDetector::getLeftmostSettledBall() {
    for (auto& ball : balls_) {
        if (ball.settled && ball.number != -1) {
            return &ball;
        }
    }
    return nullptr;
}

void BallDetector::reset() {
    balls_.clear();
    prev_balls_.clear();
    frame_count_ = 0;
}