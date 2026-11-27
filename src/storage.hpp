#pragma once

#include "face_engine.hpp"

#include <string>

namespace faceid {

enum class StorageStatus {
    Ok,
    NotFound,
    InvalidUser,
    PermissionDenied,
    Corrupt,
    IoError,
};

struct StorageResult {
    StorageStatus status = StorageStatus::IoError;
    std::string message;

    [[nodiscard]] bool ok() const { return status == StorageStatus::Ok; }
};

class TemplateStorage {
public:
    static constexpr const char* kDefaultDirectory = "/var/lib/pam-faceid";

    explicit TemplateStorage(std::string directory = kDefaultDirectory);

    StorageResult save(const std::string& username, const Embedding& embedding, int sample_count);
    StorageResult load(const std::string& username, Embedding& embedding);
    StorageResult remove(const std::string& username);

    [[nodiscard]] const std::string& directory() const { return directory_; }
    [[nodiscard]] std::string pathFor(const std::string& username) const;
    [[nodiscard]] static bool validUsername(const std::string& username);

private:
    std::string directory_;
};

} 
