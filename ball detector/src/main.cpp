#include <opencv2/opencv.hpp>
#include "BallDetector.h"
#include "BallTracker.h"
#include <iostream>
#include <iomanip>
#include <chrono>

void drawBallInfo(cv::Mat& frame, const BallDetector::Ball& ball, const cv::Scalar& color, const std::string& label) {
    // Draw circle
    cv::circle(frame, ball.center, static_cast<int>(ball.radius), color, 2);
    cv::circle(frame, ball.center, 3, color, -1);
    
    // Draw number
    std::string text = label + (ball.number >= 0 ? std::to_string(ball.number) : "?");
    cv::putText(frame, text, 
                cv::Point(static_cast<int>(ball.center.x) - 20, static_cast<int>(ball.center.y) - static_cast<int>(ball.radius) - 10),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    
    // Draw settlement status
    std::string status = ball.settled ? "SETTLED" : "MOVING";
    cv::putText(frame, status,
                cv::Point(static_cast<int>(ball.center.x) - 40, static_cast<int>(ball.center.y) + static_cast<int>(ball.radius) + 20),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, ball.settled ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255), 1);
    
    // Draw confidence
    if (ball.confidence > 0) {
        std::string conf_text = "Conf: " + std::to_string(static_cast<int>(ball.confidence * 100)) + "%";
        cv::putText(frame, conf_text,
                    cv::Point(static_cast<int>(ball.center.x) - 40, static_cast<int>(ball.center.y) + static_cast<int>(ball.radius) + 40),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    }
}

void drawScanZone(cv::Mat& frame, float left_ratio) {
    int scan_x = static_cast<int>(frame.cols * left_ratio);
    cv::line(frame, cv::Point(scan_x, 0), cv::Point(scan_x, frame.rows), cv::Scalar(255, 0, 255), 2);
    cv::putText(frame, "SCAN ZONE", cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 255), 2);
}

int main(int argc, char** argv) {
    // Video path
    std::string video_path = "D:/random works by gs/bingo helper/gameplay videos/balls numbers videos.mp4";
    
    // Check if video path provided as argument
    if (argc > 1) {
        video_path = argv[1];
    }
    
    // Also check build directory
    std::string build_video_path = "balls_numbers_videos.mp4";
    
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        cap.open(build_video_path);
    }
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open video: " << video_path << std::endl;
        return -1;
    }
    
    // Get video properties
    int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    double fps = cap.get(cv::CAP_PROP_FPS);
    int total_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
    
    std::cout << "Video: " << frame_width << "x" << frame_height << " @ " << fps << " FPS, " << total_frames << " frames" << std::endl;
    
    // Configure detector
    BallDetector::DetectionConfig config;
    config.min_radius = 15;
    config.max_radius = 60;
    config.settle_frames_threshold = 8;
    config.max_movement_for_settle = 2.5f;
    config.left_scan_ratio = 0.35f;
    config.number_confidence_threshold = 0.55f;
    
    BallDetector detector(config);
    detector.setVideoSize(frame_width, frame_height);
    
    BallTracker tracker(30, 50.0f);
    
    cv::Mat frame;
    int frame_num = 0;
    bool paused = false;
    bool show_preprocessed = false;
    
    // For output video
    cv::VideoWriter writer;
    std::string output_path = "ball_detection_output.mp4";
    writer.open(output_path, cv::VideoWriter::fourcc('m','p','4','v'), fps, 
                cv::Size(frame_width, frame_height), true);
    
    std::cout << "\nControls:" << std::endl;
    std::cout << "  SPACE - Pause/Resume" << std::endl;
    std::cout << "  P - Toggle preprocessed view" << std::endl;
    std::cout << "  S - Step frame (when paused)" << std::endl;
    std::cout << "  R - Reset detector" << std::endl;
    std::cout << "  Q/ESC - Quit" << std::endl;
    std::cout << "\nProcessing... Output will be saved to: " << output_path << std::endl;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    int processed_frames = 0;
    
    while (true) {
        if (!paused) {
            if (!cap.read(frame)) {
                std::cout << "End of video reached" << std::endl;
                break;
            }
            frame_num++;
            processed_frames++;
        }
        
        if (frame.empty()) break;
        
        // Process frame
        std::vector<BallDetector::Ball> balls = detector.processFrame(frame);
        tracker.update(balls);
        
        // Create display frame
        cv::Mat display = frame.clone();
        
        // Draw scan zone
        drawScanZone(display, config.left_scan_ratio);
        
        // Draw all detected balls
        for (const auto& ball : balls) {
            cv::Scalar color = ball.settled ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255);
            if (ball.number >= 0) color = cv::Scalar(255, 0, 0);  // Blue for recognized
            drawBallInfo(display, ball, color, "Ball ");
        }
        
        // Highlight leftmost settled ball
        BallTracker::TrackedBall* leftmost = tracker.getLeftmostConfirmed();
        if (leftmost) {
            cv::Scalar highlight_color(0, 255, 255);  // Yellow
            cv::circle(display, leftmost->ball.center, 
                       static_cast<int>(leftmost->ball.radius) + 5, highlight_color, 3);
            cv::putText(display, "LEFTMOST: " + std::to_string(leftmost->ball.number),
                        cv::Point(10, 60), cv::FONT_HERSHEY_SIMPLEX, 0.8, highlight_color, 2);
        }
        
        // Draw frame info
        std::string info = "Frame: " + std::to_string(frame_num) + "/" + std::to_string(total_frames);
        cv::putText(display, info, cv::Point(10, frame_height - 40), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
        
        info = "Balls detected: " + std::to_string(balls.size());
        cv::putText(display, info, cv::Point(10, frame_height - 20), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
        
        // Show preprocessed view if requested
        if (show_preprocessed) {
            cv::Mat gray = detector.preprocessFrame(frame);
            cv::cvtColor(gray, gray, cv::COLOR_GRAY2BGR);
            cv::resize(gray, gray, cv::Size(frame_width / 2, frame_height / 2));
            cv::Mat roi = display(cv::Rect(frame_width - gray.cols, 0, gray.cols, gray.rows));
            gray.copyTo(roi);
            cv::putText(display, "PREPROCESSED", cv::Point(frame_width - gray.cols, 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 1);
        }
        
        // Write to output video
        if (writer.isOpened()) {
            writer.write(display);
        }
        
        // Display
        cv::imshow("Ball Detector", display);
        
        // Handle keys
        int key = paused ? cv::waitKey(0) : cv::waitKey(1);
        
        if (key == 27 || key == 'q' || key == 'Q') {  // ESC or Q
            break;
        } else if (key == ' ' || key == 'p') {  // SPACE or P
            paused = !paused;
        } else if (key == 's' && paused) {  // Step
            // Will read next frame in next iteration
        } else if (key == 'r' || key == 'R') {  // Reset
            detector.reset();
            tracker.reset();
            std::cout << "Detector reset" << std::endl;
        } else if (key == 'v' || key == 'V') {  // Toggle preprocessed view
            show_preprocessed = !show_preprocessed;
        }
    }
    
    // Cleanup
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    
    std::cout << "\nProcessing complete!" << std::endl;
    std::cout << "Processed " << processed_frames << " frames in " << duration.count() << " ms" << std::endl;
    std::cout << "Average FPS: " << (processed_frames * 1000.0 / duration.count()) << std::endl;
    std::cout << "Output saved to: " << output_path << std::endl;
    
    cap.release();
    if (writer.isOpened()) writer.release();
    cv::destroyAllWindows();
    
    return 0;
}