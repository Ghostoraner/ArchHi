#pragma once

#include <opencv2/core.hpp>
#include <opencv2/objdetect.hpp>
#include <opencv2/videoio.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace faceid {

struct Embedding {
    std::vector<float> values;

    [[nodiscard]] bool empty() const { return values.empty(); }
    [[nodiscard]] std::size_t size() const { return values.size(); }
};

struct FaceConfig {
    std::string device = "auto";
    std::string models_dir = "/usr/share/pam-faceid/models";
    int timeout_ms = 3000;
    int samples = 3;
    double threshold = 0.363;
    bool debug = false;
};

struct FaceDetection {
    cv::Rect2f box;
    float score = 0.0F;
    std::array<cv::Point2f, 5> landmarks{};
    cv::Mat row;
};

struct QualityReport {
    bool ok = false;
    std::string reason;
    double brightness = 0.0;
    double contrast = 0.0;
    double sharpness = 0.0;
    double roll_deg = 0.0;
};

struct MatchResult {
    bool success = false;
    double best_score = -1.0;
    int matched_frames = 0;
    int valid_frames = 0;
    std::string reason;
};

struct EnrollResult {
    bool success = false;
    Embedding embedding;
    int samples_used = 0;
    std::string reason;
};

class FaceEngine {
public:
    explicit FaceEngine(FaceConfig config);
    ~FaceEngine();

    FaceEngine(const FaceEngine&) = delete;
    FaceEngine& operator=(const FaceEngine&) = delete;
    FaceEngine(FaceEngine&&) = delete;
    FaceEngine& operator=(FaceEngine&&) = delete;

    bool initialize(std::string& error);
    void setLogger(std::function<void(const std::string&)> logger);

    bool openCamera(std::string& error);
    void closeCamera();
    [[nodiscard]] bool cameraOpen() const;

    bool enroll(int target_samples, EnrollResult& result);
    bool verify(const Embedding& reference, MatchResult& result);
    bool readAndExtract(Embedding& embedding, QualityReport& quality, std::string& error);

    bool detectSingleFace(const cv::Mat& frame, FaceDetection& detection, std::string& error);
    bool checkQuality(const cv::Mat& frame, const FaceDetection& detection, QualityReport& report) const;
    bool extractEmbedding(const cv::Mat& frame, const FaceDetection& detection, Embedding& embedding, std::string& error);

    [[nodiscard]] const FaceConfig& config() const { return config_; }
    [[nodiscard]] static double cosineSimilarity(const Embedding& a, const Embedding& b);

private:
    bool readFrame(cv::Mat& frame, std::string& error);
    bool openDevice(const std::string& source, std::string& error);
    void log(const std::string& message) const;
    [[nodiscard]] std::string findModel(const std::vector<std::string>& names) const;

    FaceConfig config_;
    cv::Ptr<cv::FaceDetectorYN> detector_;
    cv::Ptr<cv::FaceRecognizerSF> recognizer_;
    cv::VideoCapture capture_;
    std::string camera_path_;
    std::function<void(const std::string&)> logger_;
};

} 
