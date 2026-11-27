#include "storage.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

namespace faceid {
namespace {

constexpr char kMagic[8] = {'P', 'A', 'M', 'F', 'I', 'D', '1', '\0'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kHeaderSize = 108;
constexpr std::uint32_t kFlagUnitNorm = 1;
constexpr std::uint32_t kMaxEmbeddingDimension = 4096;
constexpr std::size_t kUsernameFieldSize = 64;
constexpr std::size_t kMaxFileSize = 1U << 20;

struct FileHeader {
    std::uint32_t version = 0;
    std::uint32_t header_size = 0;
    std::uint32_t dimension = 0;
    std::uint32_t sample_count = 0;
    std::uint32_t flags = 0;
    std::uint64_t created_at = 0;
    std::string username;
    std::uint32_t payload_size = 0;
    std::uint32_t payload_crc = 0;
};

std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    static const auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t value = i;
            for (int bit = 0; bit < 8; ++bit) {
                value = (value & 1U) ? (0xEDB88320U ^ (value >> 1U)) : (value >> 1U);
            }
            values[i] = value;
        }
        return values;
    }();

    std::uint32_t result = 0xFFFFFFFFU;
    for (std::size_t i = 0; i < size; ++i) {
        result = table[(result ^ data[i]) & 0xFFU] ^ (result >> 8U);
    }
    return result ^ 0xFFFFFFFFU;
}

void putU32(std::vector<std::uint8_t>& buffer, std::uint32_t value) {
    buffer.push_back(static_cast<std::uint8_t>(value & 0xFFU));
    buffer.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
    buffer.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
    buffer.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
}

void putU64(std::vector<std::uint8_t>& buffer, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        buffer.push_back(static_cast<std::uint8_t>((value >> shift) & 0xFFU));
    }
}

class Reader {
public:
    explicit Reader(const std::vector<std::uint8_t>& data) : data_(data) {}

    bool bytes(void* destination, std::size_t size) {
        if (position_ + size > data_.size()) {
            return false;
        }
        std::memcpy(destination, data_.data() + position_, size);
        position_ += size;
        return true;
    }

    bool u32(std::uint32_t& value) {
        if (position_ + 4 > data_.size()) {
            return false;
        }
        value = static_cast<std::uint32_t>(data_[position_]) |
                (static_cast<std::uint32_t>(data_[position_ + 1]) << 8U) |
                (static_cast<std::uint32_t>(data_[position_ + 2]) << 16U) |
                (static_cast<std::uint32_t>(data_[position_ + 3]) << 24U);
        position_ += 4;
        return true;
    }

    bool u64(std::uint64_t& value) {
        if (position_ + 8 > data_.size()) {
            return false;
        }
        value = 0;
        for (int index = 0; index < 8; ++index) {
            value |= static_cast<std::uint64_t>(data_[position_ + index]) << (index * 8);
        }
        position_ += 8;
        return true;
    }

    [[nodiscard]] std::size_t position() const { return position_; }

private:
    const std::vector<std::uint8_t>& data_;
    std::size_t position_ = 0;
};

bool writeAll(int fd, const std::uint8_t* data, std::size_t size) {
    std::size_t written = 0;
    while (written < size) {
        const ssize_t result = ::write(fd, data + written, size - written);
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (result == 0) {
            return false;
        }
        written += static_cast<std::size_t>(result);
    }
    return true;
}

bool readAll(int fd, std::vector<std::uint8_t>& data) {
    data.clear();
    std::uint8_t buffer[8192];
    while (true) {
        const ssize_t result = ::read(fd, buffer, sizeof(buffer));
        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        if (result == 0) {
            return true;
        }
        const std::size_t chunk = static_cast<std::size_t>(result);
        if (data.size() + chunk > kMaxFileSize) {
            errno = EFBIG;
            return false;
        }
        data.insert(data.end(), buffer, buffer + chunk);
    }
}

StorageResult errorResult(StorageStatus status, std::string message) {
    return StorageResult{status, std::move(message)};
}

StorageResult openDirectory(const std::string& directory, bool create, int& fd) {
    fd = -1;
    if (create) {
        if (::mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST) {
            return errorResult(StorageStatus::IoError,
                               "cannot create template directory " + directory + ": " + std::strerror(errno));
        }
    }

    fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        const int saved = errno;
        if (saved == ENOENT) {
            return errorResult(StorageStatus::NotFound, "template directory does not exist");
        }
        if (saved == ELOOP) {
            return errorResult(StorageStatus::PermissionDenied, "refusing symlinked template directory");
        }
        if (saved == EACCES) {
            return errorResult(StorageStatus::PermissionDenied, "permission denied on template directory");
        }
        return errorResult(StorageStatus::IoError,
                           "cannot open template directory: " + std::string(std::strerror(saved)));
    }

    struct stat info {};
    if (::fstat(fd, &info) != 0) {
        const int saved = errno;
        ::close(fd);
        fd = -1;
        return errorResult(StorageStatus::IoError, "cannot stat template directory: " + std::string(std::strerror(saved)));
    }
    if (!S_ISDIR(info.st_mode)) {
        ::close(fd);
        fd = -1;
        return errorResult(StorageStatus::PermissionDenied, "template path is not a directory");
    }

    const uid_t current_uid = ::geteuid();
    const uid_t expected_uid = current_uid == 0 ? 0 : current_uid;
    if (info.st_uid != expected_uid) {
        ::close(fd);
        fd = -1;
        return errorResult(StorageStatus::PermissionDenied, "template directory has an unsafe owner");
    }
    if (current_uid == 0 && (info.st_mode & 0077) != 0) {
        ::close(fd);
        fd = -1;
        return errorResult(StorageStatus::PermissionDenied, "template directory must be accessible only by root");
    }

    return StorageResult{StorageStatus::Ok, {}};
}

StorageResult parseTemplate(const std::vector<std::uint8_t>& data, const std::string& username,
                            Embedding& embedding) {
    if (data.size() < kHeaderSize + 4) {
        return errorResult(StorageStatus::Corrupt, "template file is truncated");
    }

    Reader reader(data);
    char magic[8] = {};
    if (!reader.bytes(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return errorResult(StorageStatus::Corrupt, "invalid template signature");
    }

    FileHeader header;
    char username_bytes[kUsernameFieldSize] = {};
    if (!reader.u32(header.version) || !reader.u32(header.header_size) || !reader.u32(header.dimension) ||
        !reader.u32(header.sample_count) || !reader.u32(header.flags) || !reader.u64(header.created_at) ||
        !reader.bytes(username_bytes, sizeof(username_bytes)) || !reader.u32(header.payload_size) ||
        !reader.u32(header.payload_crc)) {
        return errorResult(StorageStatus::Corrupt, "template header is truncated");
    }

    if (header.version != kVersion) {
        return errorResult(StorageStatus::Corrupt, "unsupported template version");
    }
    if (header.header_size != kHeaderSize || reader.position() != kHeaderSize) {
        return errorResult(StorageStatus::Corrupt, "unexpected template header size");
    }
    if (header.dimension == 0 || header.dimension > kMaxEmbeddingDimension) {
        return errorResult(StorageStatus::Corrupt, "invalid embedding dimension");
    }
    if (header.sample_count == 0) {
        return errorResult(StorageStatus::Corrupt, "invalid template sample count");
    }
    if (header.payload_size != header.dimension * static_cast<std::uint32_t>(sizeof(float))) {
        return errorResult(StorageStatus::Corrupt, "invalid embedding payload size");
    }
    if (data.size() != kHeaderSize + header.payload_size) {
        return errorResult(StorageStatus::Corrupt, "invalid template file size");
    }
    if ((header.flags & kFlagUnitNorm) == 0) {
        return errorResult(StorageStatus::Corrupt, "template is not normalized");
    }

    const auto username_end = std::find(username_bytes, username_bytes + kUsernameFieldSize, '\0');
    if (username_end == username_bytes + kUsernameFieldSize) {
        return errorResult(StorageStatus::Corrupt, "template username is not terminated");
    }
    header.username.assign(username_bytes, username_end);
    if (header.username != username) {
        return errorResult(StorageStatus::PermissionDenied, "template belongs to a different user");
    }

    const std::uint8_t* payload = data.data() + kHeaderSize;
    if (crc32(payload, header.payload_size) != header.payload_crc) {
        return errorResult(StorageStatus::Corrupt, "template checksum mismatch");
    }

    std::vector<std::uint8_t> payload_bytes(payload, payload + header.payload_size);
    Reader float_reader(payload_bytes);
    Embedding result;
    result.values.reserve(header.dimension);
    for (std::uint32_t index = 0; index < header.dimension; ++index) {
        std::uint32_t bits = 0;
        if (!float_reader.u32(bits)) {
            return errorResult(StorageStatus::Corrupt, "template payload is truncated");
        }
        result.values.push_back(std::bit_cast<float>(bits));
    }

    double norm = 0.0;
    for (float value : result.values) {
        if (!std::isfinite(value)) {
            return errorResult(StorageStatus::Corrupt, "template contains invalid values");
        }
        norm += static_cast<double>(value) * static_cast<double>(value);
    }
    if (norm <= 1e-9) {
        return errorResult(StorageStatus::Corrupt, "template is empty");
    }

    embedding = std::move(result);
    return StorageResult{StorageStatus::Ok, {}};
}

} // namespace

TemplateStorage::TemplateStorage(std::string directory) : directory_(std::move(directory)) {}

bool TemplateStorage::validUsername(const std::string& username) {
    if (username.empty() || username.size() >= kUsernameFieldSize) {
        return false;
    }
    if (username == "." || username == "..") {
        return false;
    }
    for (const unsigned char character : username) {
        if (character == '/' || character == '\\' || character == '\0' || character < 0x20 || character == 0x7F) {
            return false;
        }
    }
    return true;
}

std::string TemplateStorage::pathFor(const std::string& username) const {
    return directory_ + "/" + username + ".bin";
}

StorageResult TemplateStorage::save(const std::string& username, const Embedding& embedding, int sample_count) {
    if (!validUsername(username)) {
        return errorResult(StorageStatus::InvalidUser, "invalid username");
    }
    if (embedding.values.empty() || embedding.values.size() > kMaxEmbeddingDimension) {
        return errorResult(StorageStatus::IoError, "invalid embedding dimension");
    }
    if (sample_count <= 0) {
        return errorResult(StorageStatus::IoError, "invalid sample count");
    }

    std::vector<std::uint8_t> payload;
    payload.reserve(embedding.values.size() * sizeof(float));
    for (float value : embedding.values) {
        if (!std::isfinite(value)) {
            return errorResult(StorageStatus::IoError, "embedding contains invalid values");
        }
        putU32(payload, std::bit_cast<std::uint32_t>(value));
    }

    std::vector<std::uint8_t> header;
    header.reserve(kHeaderSize);
    header.insert(header.end(), kMagic, kMagic + sizeof(kMagic));
    putU32(header, kVersion);
    putU32(header, kHeaderSize);
    putU32(header, static_cast<std::uint32_t>(embedding.values.size()));
    putU32(header, static_cast<std::uint32_t>(sample_count));
    putU32(header, kFlagUnitNorm);
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now).count();
    putU64(header, static_cast<std::uint64_t>(seconds));
    char username_bytes[kUsernameFieldSize] = {};
    std::memcpy(username_bytes, username.data(), username.size());
    header.insert(header.end(), username_bytes, username_bytes + sizeof(username_bytes));
    putU32(header, static_cast<std::uint32_t>(payload.size()));
    putU32(header, crc32(payload.data(), payload.size()));

    if (header.size() != kHeaderSize) {
        return errorResult(StorageStatus::IoError, "internal header size mismatch");
    }

    std::vector<std::uint8_t> file;
    file.reserve(header.size() + payload.size());
    file.insert(file.end(), header.begin(), header.end());
    file.insert(file.end(), payload.begin(), payload.end());

    int directory_fd = -1;
    StorageResult directory_result = openDirectory(directory_, true, directory_fd);
    if (!directory_result.ok()) {
        return directory_result;
    }

    const std::string final_name = username + ".bin";
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    std::string temporary_name = "." + username + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(stamp);

    int file_fd = -1;
    for (int attempt = 0; attempt < 16 && file_fd < 0; ++attempt) {
        file_fd = ::openat(directory_fd, temporary_name.c_str(),
                           O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (file_fd < 0 && errno == EEXIST) {
            temporary_name += "x";
            continue;
        }
        if (file_fd < 0) {
            const int saved = errno;
            ::close(directory_fd);
            return errorResult(StorageStatus::IoError,
                               "cannot create temporary template: " + std::string(std::strerror(saved)));
        }
    }
    if (file_fd < 0) {
        ::close(directory_fd);
        return errorResult(StorageStatus::IoError, "cannot create unique temporary template");
    }

    bool failed = false;
    std::string failure_message;
    if (::geteuid() == 0) {
        if (::fchown(file_fd, 0, 0) != 0) {
            failed = true;
            failure_message = "cannot set template ownership: " + std::string(std::strerror(errno));
        }
    }
    if (!failed && ::fchmod(file_fd, 0600) != 0) {
        failed = true;
        failure_message = "cannot set template permissions: " + std::string(std::strerror(errno));
    }
    if (!failed && !writeAll(file_fd, file.data(), file.size())) {
        failed = true;
        failure_message = "cannot write template: " + std::string(std::strerror(errno));
    }
    if (!failed && ::fsync(file_fd) != 0) {
        failed = true;
        failure_message = "cannot flush template: " + std::string(std::strerror(errno));
    }
    if (::close(file_fd) != 0 && !failed) {
        failed = true;
        failure_message = "cannot close template: " + std::string(std::strerror(errno));
    }

    if (!failed && ::renameat(directory_fd, temporary_name.c_str(), directory_fd, final_name.c_str()) != 0) {
        failed = true;
        failure_message = "cannot install template: " + std::string(std::strerror(errno));
    }
    if (failed) {
        ::unlinkat(directory_fd, temporary_name.c_str(), 0);
        ::close(directory_fd);
        return errorResult(StorageStatus::IoError, failure_message);
    }

    if (::fsync(directory_fd) != 0) {
        ::close(directory_fd);
        return errorResult(StorageStatus::IoError, "cannot flush template directory");
    }
    ::close(directory_fd);
    return StorageResult{StorageStatus::Ok, {}};
}

StorageResult TemplateStorage::load(const std::string& username, Embedding& embedding) {
    if (!validUsername(username)) {
        return errorResult(StorageStatus::InvalidUser, "invalid username");
    }

    int directory_fd = -1;
    StorageResult directory_result = openDirectory(directory_, false, directory_fd);
    if (!directory_result.ok()) {
        return directory_result;
    }

    const std::string filename = username + ".bin";
    const int file_fd = ::openat(directory_fd, filename.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (file_fd < 0) {
        const int saved = errno;
        ::close(directory_fd);
        if (saved == ENOENT) {
            return errorResult(StorageStatus::NotFound, "template not found");
        }
        if (saved == ELOOP) {
            return errorResult(StorageStatus::PermissionDenied, "refusing symlinked template file");
        }
        if (saved == EACCES) {
            return errorResult(StorageStatus::PermissionDenied, "permission denied reading template");
        }
        return errorResult(StorageStatus::IoError,
                           "cannot open template: " + std::string(std::strerror(saved)));
    }

    struct stat info {};
    if (::fstat(file_fd, &info) != 0) {
        const int saved = errno;
        ::close(file_fd);
        ::close(directory_fd);
        return errorResult(StorageStatus::IoError, "cannot stat template: " + std::string(std::strerror(saved)));
    }
    const uid_t expected_uid = ::geteuid() == 0 ? 0 : ::geteuid();
    if (!S_ISREG(info.st_mode) || info.st_uid != expected_uid || (info.st_mode & 0077) != 0) {
        ::close(file_fd);
        ::close(directory_fd);
        return errorResult(StorageStatus::PermissionDenied, "template file has unsafe metadata");
    }
    if (info.st_size <= 0 || static_cast<std::uint64_t>(info.st_size) > kMaxFileSize) {
        ::close(file_fd);
        ::close(directory_fd);
        return errorResult(StorageStatus::Corrupt, "template file has invalid size");
    }

    std::vector<std::uint8_t> data;
    if (!readAll(file_fd, data)) {
        const int saved = errno;
        ::close(file_fd);
        ::close(directory_fd);
        return errorResult(StorageStatus::Corrupt,
                           "cannot read template: " + std::string(std::strerror(saved)));
    }
    ::close(file_fd);
    ::close(directory_fd);

    return parseTemplate(data, username, embedding);
}

StorageResult TemplateStorage::remove(const std::string& username) {
    if (!validUsername(username)) {
        return errorResult(StorageStatus::InvalidUser, "invalid username");
    }

    int directory_fd = -1;
    StorageResult directory_result = openDirectory(directory_, false, directory_fd);
    if (!directory_result.ok()) {
        return directory_result;
    }

    const std::string filename = username + ".bin";
    if (::unlinkat(directory_fd, filename.c_str(), 0) != 0) {
        const int saved = errno;
        ::close(directory_fd);
        if (saved == ENOENT) {
            return errorResult(StorageStatus::NotFound, "template not found");
        }
        return errorResult(StorageStatus::IoError,
                           "cannot remove template: " + std::string(std::strerror(saved)));
    }

    if (::fsync(directory_fd) != 0) {
        ::close(directory_fd);
        return errorResult(StorageStatus::IoError, "cannot flush template directory");
    }
    ::close(directory_fd);
    return StorageResult{StorageStatus::Ok, {}};
}

} 