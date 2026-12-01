#include "NumberRecognizer.h"
#include <algorithm>
#include <cmath>
#include <iostream>

NumberRecognizer::NumberRecognizer() {
    generateSyntheticTemplates();
}

cv::Mat NumberRecognizer::preprocessForMatching(const cv::Mat& roi) {
    cv::Mat gray, binary, processed;
    
    if (roi.channels() == 3) {
        cv::cvtColor(roi, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = roi.clone();
    }
    
    // Enhance contrast
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(3.0, cv::Size(8, 8));
    clahe->apply(gray, processed);
    
    // Adaptive threshold for binarization
    cv::adaptiveThreshold(processed, binary, 255, 
                          cv::ADAPTIVE_THRESH_GAUSSIAN_C, 
                          cv::THRESH_BINARY_INV, 11, 2);
    
    // Morphological operations to clean up
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    cv::morphologyEx(binary, binary, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(binary, binary, cv::MORPH_OPEN, kernel);
    
    // Resize to template size
    cv::Mat resized;
    cv::resize(binary, resized, template_size_);
    
    return resized;
}

cv::Mat NumberRecognizer::extractNumberRegion(const cv::Mat& ball_roi) {
    // The number is typically in the center of the ball
    // Create a circular mask to extract just the center region
    cv::Mat mask = cv::Mat::zeros(ball_roi.size(), CV_8UC1);
    cv::Point center(ball_roi.cols / 2, ball_roi.rows / 2);
    int radius = std::min(ball_roi.cols, ball_roi.rows) / 3;
    cv::circle(mask, center, radius, cv::Scalar(255), -1);
    
    cv::Mat extracted;
    ball_roi.copyTo(extracted, mask);
    
    // Crop to the circular region
    cv::Rect roi_rect(center.x - radius, center.y - radius, radius * 2, radius * 2);
    roi_rect &= cv::Rect(0, 0, ball_roi.cols, ball_roi.rows);
    
    return extracted(roi_rect);
}

std::pair<int, float> NumberRecognizer::matchTemplate(const cv::Mat& processed_roi) {
    float best_score = -1.0f;
    int best_number = -1;
    
    for (size_t i = 0; i < templates_.size(); ++i) {
        const cv::Mat& tmpl = templates_[i];
        if (tmpl.empty()) continue;
        
        cv::Mat result;
        // Use normalized cross-correlation
        cv::matchTemplate(processed_roi, tmpl, result, cv::TM_CCOEFF_NORMED);
        
        double min_val, max_val;
        cv::Point min_loc, max_loc;
        cv::minMaxLoc(result, &min_val, &max_val, &min_loc, &max_loc);
        
        if (max_val > best_score) {
            best_score = static_cast<float>(max_val);
            best_number = template_numbers_[i];
        }
    }
    
    return {best_number, best_score};
}

int NumberRecognizer::recognizeNumber(const cv::Mat& ball_roi, float& confidence) {
    // Extract number region from ball
    cv::Mat number_region = extractNumberRegion(ball_roi);
    
    // Preprocess for template matching
    cv::Mat processed = preprocessForMatching(number_region);
    
    // Match against templates
    auto [number, score] = matchTemplate(processed);
    
    confidence = score;
    
    if (score >= confidence_threshold_) {
        return number;
    }
    
    return -1;
}

bool NumberRecognizer::loadTemplates(const std::string& template_dir) {
    templates_.clear();
    template_numbers_.clear();
    
    // Try to load templates for numbers 1-90
    for (int num = 1; num <= 90; ++num) {
        std::string path = template_dir + "/" + std::to_string(num) + ".png";
        cv::Mat tmpl = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (!tmpl.empty()) {
            cv::Mat resized;
            cv::resize(tmpl, resized, template_size_);
            
            // Binarize
            cv::Mat binary;
            cv::threshold(resized, binary, 127, 255, cv::THRESH_BINARY_INV);
            
            templates_.push_back(binary);
            template_numbers_.push_back(num);
        }
    }
    
    if (templates_.empty()) {
        std::cout << "No templates loaded, using synthetic templates" << std::endl;
        generateSyntheticTemplates();
        return false;
    }
    
    std::cout << "Loaded " << templates_.size() << " templates" << std::endl;
    return true;
}

void NumberRecognizer::generateSyntheticTemplates() {
    templates_.clear();
    template_numbers_.clear();
    
    // Generate synthetic digit templates using OpenCV's font
    const int font_face = cv::FONT_HERSHEY_SIMPLEX;
    const double font_scale = 1.2;
    const int thickness = 2;
    
    for (int num = 1; num <= 90; ++num) {
        cv::Mat tmpl = cv::Mat::zeros(template_size_, CV_8UC1);
        std::string text = std::to_string(num);
        
        // Get text size
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(text, font_face, font_scale, thickness, &baseline);
        
        // Center the text
        cv::Point text_org(
            (template_size_.width - text_size.width) / 2,
            (template_size_.height + text_size.height) / 2
        );
        
        cv::putText(tmpl, text, text_org, font_face, font_scale, cv::Scalar(255), thickness);
        
        templates_.push_back(tmpl);
        template_numbers_.push_back(num);
    }
    
    std::cout << "Generated " << templates_.size() << " synthetic templates" << std::endl;
}