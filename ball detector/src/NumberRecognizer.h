#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <array>

class NumberRecognizer {
public:
    NumberRecognizer();
    
    // Recognize number from ball ROI, returns -1 if not recognized
    // confidence is output parameter (0.0 - 1.0)
    int recognizeNumber(const cv::Mat& ball_roi, float& confidence);
    
    // Load template images for numbers 1-90 (or 1-75 for US bingo)
    bool loadTemplates(const std::string& template_dir);
    
    // Generate synthetic templates if no template directory provided
    void generateSyntheticTemplates();

private:
    std::vector<cv::Mat> templates_;  // Index 0 = number 1, etc.
    std::vector<int> template_numbers_;
    cv::Size template_size_ = cv::Size(64, 64);
    float confidence_threshold_ = 0.6f;
    
    // Preprocess ball ROI for template matching
    cv::Mat preprocessForMatching(const cv::Mat& roi);
    
    // Extract the circular number region from ball
    cv::Mat extractNumberRegion(const cv::Mat& ball_roi);
    
    // Template matching with multiple methods
    std::pair<int, float> matchTemplate(const cv::Mat& processed_roi);
};