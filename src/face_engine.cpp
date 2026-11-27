#include "face_engine.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>
#include <utility>

namespace faceid {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kMinFacePixels = 80;
constexpr double kMinFaceFraction = 0.10;
constexpr double kMinBrightness = 35.0;
constexpr double kMaxBrightness = 225.0;
constexpr double kMinContrast = 15.0;
constexpr double kMinSharpness = 45.0;
constexpr double kMaxRollDegrees = 20.0;

struct CameraNode {
    int index = 0;
    std::string path;
    std::string name;
    bool infrared = false;
};

std::string toLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

bool looksInfrared(const std::string& name) {
    const std::string lower = toLower(name);
    if (lower.find("infrared") != std::string::npos) {
        return true;
    }
    if (lower.find("ir camera") != std::string::npos || lower.find("ir-camera") != std::string::npos ||
        lower.find("ir_camera") != std::string::npos) {
        return true;
    }
    if (lower.rfind("ir ", 0) == 0 || lower.rfind("ir-", 0) == 0 || lower.rfind("ir_", 0) == 0) {
        return true;
    }
    return lower.find(" ir ") != std::string::npos;
}

bool isDigits(const std::string& value);
bool parseCameraIndex(const std::string& text, int& index);

std::vector<CameraNode> enumerateCameras() {
    namespace fs = std::filesystem;
    std::vector<CameraNode> result;

    std::error_code ec;
    const fs::path sysfs("/sys/class/video4linux");
    if (fs::is_directory(sysfs, ec)) {
        for (const auto& entry : fs::directory_iterator(sysfs, ec)) {
            if (ec) {
                break;
            }
            const std::string filename = entry.path().filename().string();
            if (filename.rfind("video", 0) != 0) {
                continue;
            }
            std::string index_text = filename.substr(5);
            if (index_text.empty() ||
                !std::all_of(index_text.begin(), index_text.end(), [](unsigned char c) { return std::isdigit(c); })) {
                continue;
            }
            int parsed_index = 0;
            if (!parseCameraIndex(index_text, parsed_index)) {
                continue;
            }
            CameraNode node;
            node.index = parsed_index;
            node.path = "/dev/" + filename;
            std::ifstream name_file(entry.path() / "name");
            if (name_file) {
                std::getline(name_file, node.name);
            }
            node.infrared = looksInfrared(node.name);
            result.push_back(std::move(node));
        }
    }

    if (result.empty()) {
        for (int index = 0; index < 10; ++index) {
            CameraNode node;
            node.index = index;
            node.path = "/dev/video" + std::to_string(index);
            node.name = "video" + std::to_string(index);
            result.push_back(std::move(node));
        }
    }

    std::sort(result.begin(), result.end(), [](const CameraNode& left, const CameraNode& right) {
        return left.index < right.index;
    });
    return result;
}

bool isDigits(const std::string& value) {
    return !value.empty() &&
           std::all_of(value.begin(), value.end(), [](unsigned char c) { return std::isdigit(c); });
}

bool parseCameraIndex(const std::string& text, int& index) {
    if (!isDigits(text)) {
        return false;
    }
    int parsed = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() || parsed < 0) {
        return false;
    }
    index = parsed;
    return true;
}

cv::Mat toBgr(const cv::Mat& frame) {
    if (frame.channels() == 3) {
        return frame;
    }
    cv::Mat converted;
    if (frame.channels() == 1) {
        cv::cvtColor(frame, converted, cv::COLOR_GRAY2BGR);
    } else if (frame.channels() == 4) {
        cv::cvtColor(frame, converted, cv::COLOR_BGRA2BGR);
    }
    return converted;
}

void normalizeEmbedding(Embedding& embedding) {
    double sum = 0.0;
    for (float value : embedding.values) {
        sum += static_cast<double>(value) * static_cast<double>(value);
    }
    const double norm = std::sqrt(sum);
    if (norm <= 1e-12) {
        return;
    }
    for (float& value : embedding.values) {
        value = static_cast<float>(static_cast<double>(value) / norm);
    }
}

} // namespace

FaceEngine::FaceEngine(FaceConfig config) : config_(std::move(config)) {}

FaceEngine::~FaceEngine() {
    closeCamera();
}

void FaceEngine::setLogger(std::function<void(const std::string&)> logger) {
    logger_ = std::move(logger);
}

void FaceEngine::log(const std::string& message) const {
    if (logger_) {
        logger_(message);
    }
}

std::string FaceEngine::findModel(const std::vector<std::string>& names) const {
    namespace fs = std::filesystem;
    for (const auto& name : names) {
        const fs::path path = fs::path(config_.models_dir) / name;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            return path.string();
        }
    }
    return {};
}

bool FaceEngine::initialize(std::string& error) {
    try {
        const std::string detector_path = findModel(
            {"face_detection_yunet_2023mar.onnx", "yunet.onnx", "face_detection_yunet.onnx"});
        if (detector_path.empty()) {
            error = "YuNet model not found in " + config_.models_dir;
            return false;
        }

        const std::string recognizer_path = findModel(
            {"face_recognition_sface_2021dec.onnx", "sface.onnx", "face_recognition_sface.onnx"});
        if (recognizer_path.empty()) {
            error = "SFace model not found in " + config_.models_dir;
            return false;
        }

        detector_ = cv::FaceDetectorYN::create(detector_path, "", cv::Size(320, 320), 0.80F, 0.30F, 5000);
        recognizer_ = cv::FaceRecognizerSF::create(recognizer_path, "");
        if (!detector_ || !recognizer_) {
            error = "failed to initialize OpenCV face models";
            return false;
        }
        log("loaded models from " + config_.models_dir);
        return true;
    } catch (const cv::Exception& exception) {
        error = std::string("OpenCV model initialization failed: ") + exception.what();
        return false;
    } catch (const std::exception& exception) {
        error = std::string("model initialization failed: ") + exception.what();
        return false;
    }
}

bool FaceEngine::openDevice(const std::string& source, std::string& error) {
    capture_.release();
    camera_path_.clear();

    int camera_index = -1;
    const bool numeric_source = parseCameraIndex(source, camera_index);
    cv::VideoCapture candidate;
    bool opened = false;
    if (numeric_source) {
        opened = candidate.open(camera_index, cv::CAP_V4L2);
    } else {
        opened = candidate.open(source, cv::CAP_V4L2);
    }
    if (!opened) {
        if (numeric_source) {
            opened = candidate.open(camera_index);
        } else {
            opened = candidate.open(source);
        }
    }
    if (!opened) {
        error = "cannot open camera " + source;
        return false;
    }

    candidate.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    candidate.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    candidate.set(cv::CAP_PROP_FPS, 30);

    cv::Mat probe;
    bool readable = false;
    for (int attempt = 0; attempt < 5; ++attempt) {
        if (candidate.read(probe) && !probe.empty()) {
            readable = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!readable) {
        candidate.release();
        error = "camera " + source + " opened but produced no frames";
        return false;
    }

    capture_ = std::move(candidate);
    camera_path_ = source;
    log("using camera " + source);
    return true;
}

bool FaceEngine::openCamera(std::string& error) {
    closeCamera();

    if (config_.device.empty() || config_.device == "auto" || config_.device == "ir" || config_.device == "rgb") {
        std::vector<CameraNode> nodes = enumerateCameras();
        const bool want_ir = config_.device == "ir";
        const bool want_rgb = config_.device == "rgb";

        if (want_ir) {
            nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const CameraNode& node) {
                            return !node.infrared;
                        }),
                        nodes.end());
        } else if (want_rgb) {
            std::stable_sort(nodes.begin(), nodes.end(), [](const CameraNode& left, const CameraNode& right) {
                return (!left.infrared) && right.infrared;
            });
        } else {
            std::stable_sort(nodes.begin(), nodes.end(), [](const CameraNode& left, const CameraNode& right) {
                return left.infrared && !right.infrared;
            });
        }

        if (nodes.empty()) {
            error = "no matching V4L2 camera found";
            return false;
        }

        std::string last_error;
        for (const auto& node : nodes) {
            std::string attempt_error;
            if (openDevice(node.path, attempt_error)) {
                return true;
            }
            last_error = std::move(attempt_error);
            log("camera probe failed: " + last_error);
        }
        error = last_error.empty() ? "no usable camera found" : last_error;
        return false;
    }

    return openDevice(config_.device, error);
}

void FaceEngine::closeCamera() {
    if (capture_.isOpened()) {
        capture_.release();
    }
    camera_path_.clear();
}

bool FaceEngine::cameraOpen() const {
    return capture_.isOpened();
}

bool FaceEngine::readFrame(cv::Mat& frame, std::string& error) {
    if (!capture_.isOpened()) {
        error = "camera is not open";
        return false;
    }
    if (!capture_.read(frame) || frame.empty()) {
        error = "failed to read camera frame";
        return false;
    }
    return true;
}

bool FaceEngine::detectSingleFace(const cv::Mat& frame, FaceDetection& detection, std::string& error) {
    if (!detector_) {
        error = "face detector is not initialized";
        return false;
    }
    if (frame.empty()) {
        error = "empty frame";
        return false;
    }

    try {
        cv::Mat bgr = toBgr(frame);
        if (bgr.empty()) {
            error = "unsupported frame format";
            return false;
        }
        detector_->setInputSize(bgr.size());
        cv::Mat faces;
        detector_->detect(bgr, faces);
        if (faces.empty() || faces.rows == 0) {
            error = "no face detected";
            return false;
        }
        if (faces.rows != 1) {
            error = "multiple faces detected";
            return false;
        }

        const cv::Mat row = faces.row(0).clone();
        if (row.cols < 15) {
            error = "invalid detector output";
            return false;
        }

        FaceDetection found;
        found.row = row;
        found.box = cv::Rect2f(row.at<float>(0, 0), row.at<float>(0, 1), row.at<float>(0, 2),
                               row.at<float>(0, 3));
        for (int i = 0; i < 5; ++i) {
            found.landmarks[static_cast<std::size_t>(i)] =
                cv::Point2f(row.at<float>(0, 4 + i * 2), row.at<float>(0, 5 + i * 2));
        }
        found.score = row.at<float>(0, 14);

        if (!std::isfinite(found.box.x) || !std::isfinite(found.box.y) || !std::isfinite(found.box.width) ||
            !std::isfinite(found.box.height) || found.box.width <= 1.0F || found.box.height <= 1.0F) {
            error = "invalid face bounding box";
            return false;
        }

        detection = std::move(found);
        return true;
    } catch (const cv::Exception& exception) {
        error = std::string("face detection failed: ") + exception.what();
        return false;
    }
}

bool FaceEngine::checkQuality(const cv::Mat& frame, const FaceDetection& detection, QualityReport& report) const {
    report = QualityReport{};
    if (frame.empty()) {
        report.reason = "empty frame";
        return false;
    }

    const double min_dimension = static_cast<double>(std::min(frame.cols, frame.rows));
    const double min_face_size = std::max(static_cast<double>(kMinFacePixels), kMinFaceFraction * min_dimension);

    if (detection.box.width < min_face_size || detection.box.height < min_face_size) {
        report.reason = "face is too small";
        return false;
    }
    if (detection.box.width > static_cast<double>(frame.cols) * 0.95 ||
        detection.box.height > static_cast<double>(frame.rows) * 0.98) {
        report.reason = "face is too close to the camera";
        return false;
    }

    const int x = std::clamp(cvRound(detection.box.x), 0, frame.cols - 1);
    const int y = std::clamp(cvRound(detection.box.y), 0, frame.rows - 1);
    const int right = std::clamp(cvRound(detection.box.x + detection.box.width), x + 1, frame.cols);
    const int bottom = std::clamp(cvRound(detection.box.y + detection.box.height), y + 1, frame.rows);
    const cv::Rect roi(x, y, right - x, bottom - y);

    cv::Mat bgr = toBgr(frame);
    if (bgr.empty()) {
        report.reason = "unsupported frame format";
        return false;
    }

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Mat face_gray = gray(roi);

    cv::Scalar mean;
    cv::Scalar deviation;
    cv::meanStdDev(face_gray, mean, deviation);
    report.brightness = mean[0];
    report.contrast = deviation[0];

    cv::Mat laplacian;
    cv::Laplacian(face_gray, laplacian, CV_64F);
    cv::Scalar lap_mean;
    cv::Scalar lap_deviation;
    cv::meanStdDev(laplacian, lap_mean, lap_deviation);
    report.sharpness = lap_deviation[0] * lap_deviation[0];

    const cv::Point2f right_eye = detection.landmarks[0];
    const cv::Point2f left_eye = detection.landmarks[1];
    if (!std::isfinite(right_eye.x) || !std::isfinite(right_eye.y) || !std::isfinite(left_eye.x) ||
        !std::isfinite(left_eye.y)) {
        report.reason = "invalid face landmarks";
        return false;
    }
    const double eye_dx = static_cast<double>(left_eye.x) - static_cast<double>(right_eye.x);
    const double eye_dy = static_cast<double>(left_eye.y) - static_cast<double>(right_eye.y);
    report.roll_deg = std::atan2(eye_dy, eye_dx) * 180.0 / kPi;
    const double eye_distance = std::hypot(eye_dx, eye_dy);

    if (eye_distance < static_cast<double>(detection.box.width) * 0.15) {
        report.reason = "invalid face landmarks";
        return false;
    }
    if (std::abs(report.roll_deg) > kMaxRollDegrees) {
        report.reason = "head is tilted too much";
        return false;
    }
    if (report.brightness < kMinBrightness || report.brightness > kMaxBrightness) {
        report.reason = "bad frame brightness";
        return false;
    }
    if (report.contrast < kMinContrast) {
        report.reason = "bad frame contrast";
        return false;
    }
    if (report.sharpness < kMinSharpness) {
        report.reason = "frame is too blurry";
        return false;
    }
    if (detection.score < 0.80F) {
        report.reason = "low face detection confidence";
        return false;
    }

    report.ok = true;
    return true;
}

bool FaceEngine::extractEmbedding(const cv::Mat& frame, const FaceDetection& detection, Embedding& embedding,
                                  std::string& error) {
    if (!recognizer_) {
        error = "face recognizer is not initialized";
        return false;
    }
    if (detection.row.empty()) {
        error = "missing face detection row";
        return false;
    }

    try {
        cv::Mat bgr = toBgr(frame);
        if (bgr.empty()) {
            error = "unsupported frame format";
            return false;
        }
        cv::Mat aligned;
        recognizer_->alignCrop(bgr, detection.row, aligned);
        if (aligned.empty()) {
            error = "face alignment failed";
            return false;
        }

        cv::Mat feature;
        recognizer_->feature(aligned, feature);
        if (feature.empty()) {
            error = "feature extraction failed";
            return false;
        }
        if (feature.type() != CV_32F) {
            feature.convertTo(feature, CV_32F);
        }
        if (!feature.isContinuous()) {
            feature = feature.clone();
        }
        feature = feature.reshape(1, 1);

        Embedding result;
        const std::size_t count = static_cast<std::size_t>(feature.total());
        if (count == 0) {
            error = "empty feature vector";
            return false;
        }
        const float* data = feature.ptr<float>(0);
        result.values.assign(data, data + count);
        normalizeEmbedding(result);

        embedding = std::move(result);
        return true;
    } catch (const cv::Exception& exception) {
        error = std::string("embedding extraction failed: ") + exception.what();
        return false;
    }
}

double FaceEngine::cosineSimilarity(const Embedding& a, const Embedding& b) {
    if (a.values.empty() || a.values.size() != b.values.size()) {
        return -1.0;
    }
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < a.values.size(); ++i) {
        const double left = a.values[i];
        const double right = b.values[i];
        dot += left * right;
        norm_a += left * left;
        norm_b += right * right;
    }
    if (norm_a <= 1e-12 || norm_b <= 1e-12) {
        return -1.0;
    }
    return dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

bool FaceEngine::readAndExtract(Embedding& embedding, QualityReport& quality, std::string& error) {
    cv::Mat frame;
    if (!readFrame(frame, error)) {
        return false;
    }
    FaceDetection detection;
    if (!detectSingleFace(frame, detection, error)) {
        return false;
    }
    if (!checkQuality(frame, detection, quality)) {
        error = quality.reason;
        return false;
    }
    return extractEmbedding(frame, detection, embedding, error);
}

bool FaceEngine::enroll(int target_samples, EnrollResult& result) {
    result = EnrollResult{};
    if (target_samples < 1) {
        result.reason = "sample count must be positive";
        return false;
    }
    if (!capture_.isOpened()) {
        std::string error;
        if (!openCamera(error)) {
            result.reason = error;
            return false;
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1000, config_.timeout_ms));
    std::vector<Embedding> samples;
    samples.reserve(static_cast<std::size_t>(target_samples));
    int consecutive_failures = 0;

    while (samples.size() < static_cast<std::size_t>(target_samples) &&
           std::chrono::steady_clock::now() < deadline) {
        cv::Mat frame;
        std::string error;
        if (!readFrame(frame, error)) {
            if (++consecutive_failures > 10) {
                result.reason = error;
                closeCamera();
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        FaceDetection detection;
        if (!detectSingleFace(frame, detection, error)) {
            consecutive_failures = 0;
            log("enroll skip: " + error);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        QualityReport quality;
        if (!checkQuality(frame, detection, quality)) {
            consecutive_failures = 0;
            log("enroll skip: " + quality.reason);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        Embedding embedding;
        if (!extractEmbedding(frame, detection, embedding, error)) {
            consecutive_failures = 0;
            log("enroll skip: " + error);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        consecutive_failures = 0;
        samples.push_back(std::move(embedding));
        std::ostringstream message;
        message << "captured valid sample " << samples.size() << "/" << target_samples;
        log(message.str());
    }

    closeCamera();

    if (samples.size() < static_cast<std::size_t>(target_samples)) {
        result.reason = "not enough valid frames before timeout";
        return false;
    }

    Embedding mean;
    mean.values.assign(samples.front().values.size(), 0.0F);
    for (const auto& sample : samples) {
        if (sample.values.size() != mean.values.size()) {
            result.reason = "inconsistent embedding dimensions";
            return false;
        }
        for (std::size_t i = 0; i < mean.values.size(); ++i) {
            mean.values[i] += sample.values[i];
        }
    }
    const float divisor = static_cast<float>(samples.size());
    for (float& value : mean.values) {
        value /= divisor;
    }
    normalizeEmbedding(mean);

    Embedding filtered;
    filtered.values.assign(mean.values.size(), 0.0F);
    int kept = 0;
    for (const auto& sample : samples) {
        if (cosineSimilarity(mean, sample) >= 0.45) {
            for (std::size_t i = 0; i < filtered.values.size(); ++i) {
                filtered.values[i] += sample.values[i];
            }
            ++kept;
        }
    }

    const int minimum_kept = std::max(3, (target_samples + 1) / 2);
    if (kept < minimum_kept) {
        result.reason = "captured samples are not consistent enough";
        return false;
    }

    const float filtered_divisor = static_cast<float>(kept);
    for (float& value : filtered.values) {
        value /= filtered_divisor;
    }
    normalizeEmbedding(filtered);
    if (filtered.values.empty()) {
        result.reason = "failed to build template";
        return false;
    }

    result.embedding = std::move(filtered);
    result.samples_used = kept;
    result.success = true;
    return true;
}

bool FaceEngine::verify(const Embedding& reference, MatchResult& result) {
    result = MatchResult{};
    if (reference.values.empty()) {
        result.reason = "empty reference template";
        return false;
    }
    if (!capture_.isOpened()) {
        std::string error;
        if (!openCamera(error)) {
            result.reason = error;
            return false;
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, config_.timeout_ms));
    const int required_samples = std::max(1, config_.samples);
    int consecutive_matches = 0;
    int read_failures = 0;

    while (std::chrono::steady_clock::now() < deadline) {
        cv::Mat frame;
        std::string error;
        if (!readFrame(frame, error)) {
            if (++read_failures > 10) {
                result.reason = error;
                closeCamera();
                return false;
            }
            consecutive_matches = 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        read_failures = 0;

        FaceDetection detection;
        if (!detectSingleFace(frame, detection, error)) {
            consecutive_matches = 0;
            log("verify skip: " + error);
            continue;
        }

        QualityReport quality;
        if (!checkQuality(frame, detection, quality)) {
            consecutive_matches = 0;
            log("verify skip: " + quality.reason);
            continue;
        }

        Embedding embedding;
        if (!extractEmbedding(frame, detection, embedding, error)) {
            consecutive_matches = 0;
            log("verify skip: " + error);
            continue;
        }

        ++result.valid_frames;
        const double score = cosineSimilarity(reference, embedding);
        if (score < 0.0) {
            result.reason = "incompatible embedding dimensions";
            closeCamera();
            return false;
        }
        result.best_score = std::max(result.best_score, score);
        if (score >= config_.threshold) {
            ++consecutive_matches;
            result.matched_frames = std::max(result.matched_frames, consecutive_matches);
            if (consecutive_matches >= required_samples) {
                result.success = true;
                result.reason = "match confirmed";
                closeCamera();
                return true;
            }
        } else {
            consecutive_matches = 0;
        }
    }

    closeCamera();
    result.reason = "face was not confirmed before timeout";
    return false;
}

} 
