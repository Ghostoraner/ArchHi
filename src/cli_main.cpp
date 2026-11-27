#include "face_engine.hpp"
#include "storage.hpp"

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <pwd.h>
#include <unistd.h>

namespace {

#ifdef FACEID_ENROLL
constexpr const char* kDefaultCommand = "enroll";
#else
constexpr const char* kDefaultCommand = "";
#endif

struct CliOptions {
    std::string command;
    std::string user;
    std::string device = "auto";
    std::string models_dir = "/usr/share/pam-faceid/models";
    int timeout_ms = -1;
    int samples = -1;
    double threshold = 0.363;
    bool debug = false;
    bool help = false;
};

void printUsage(const char* program) {
    std::cout
        << "Usage:\n"
        << "  " << program << " enroll --user USER [options]\n"
        << "  " << program << " verify --user USER [options]\n"
        << "  " << program << " remove --user USER\n\n"
        << "Options:\n"
        << "  --user USER             Local account name (required)\n"
        << "  --device DEVICE         auto, ir, rgb, /dev/videoX or camera index (default: auto)\n"
        << "  --samples N             Enroll frames or consecutive verify confirmations\n"
        << "  --threshold VALUE       Cosine similarity threshold (default: 0.363)\n"
        << "  --timeout-ms MS         Capture timeout in milliseconds\n"
        << "  --models-dir DIR        Model directory (default: /usr/share/pam-faceid/models)\n"
        << "  --debug                 Verbose diagnostics on stderr\n"
        << "  -h, --help              Show this help\n";
}

bool parseInt(const std::string& text, long& value) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    value = parsed;
    return true;
}

bool parseDouble(const std::string& text, double& value) {
    if (text.empty()) {
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double parsed = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    value = parsed;
    return true;
}

bool takeValue(int argc, char** argv, int& index, const std::string& argument, const std::string& name,
               std::string& value, std::string& error) {
    const std::string prefix = name + "=";
    if (argument.rfind(prefix, 0) == 0) {
        value = argument.substr(prefix.size());
        return true;
    }
    if (argument == name) {
        if (index + 1 >= argc) {
            error = "missing value for " + name;
            return false;
        }
        value = argv[++index];
        return true;
    }
    return false;
}

bool parseArguments(int argc, char** argv, CliOptions& options, std::string& error) {
    int index = 1;
    if (index < argc && argv[index] != nullptr && argv[index][0] != '-') {
        const std::string candidate = argv[index];
        if (candidate == "enroll" || candidate == "verify" || candidate == "remove" || candidate == "help") {
            options.command = candidate;
            ++index;
        } else {
            error = "unknown command: " + candidate;
            return false;
        }
    }
    if (options.command.empty()) {
        options.command = kDefaultCommand;
    }

    for (; index < argc; ++index) {
        const std::string argument = argv[index] != nullptr ? argv[index] : "";
        if (argument.empty()) {
            continue;
        }
        if (argument == "-h" || argument == "--help") {
            options.help = true;
            continue;
        }
        if (argument == "--debug") {
            options.debug = true;
            continue;
        }

        std::string value;
        if (argument == "--user" || argument.rfind("--user=", 0) == 0) {
            if (!takeValue(argc, argv, index, argument, "--user", value, error)) {
                return false;
            }
            options.user = value;
            continue;
        }
        if (argument == "--device" || argument.rfind("--device=", 0) == 0) {
            if (!takeValue(argc, argv, index, argument, "--device", value, error)) {
                return false;
            }
            options.device = value;
            continue;
        }
        if (argument == "--models-dir" || argument.rfind("--models-dir=", 0) == 0) {
            if (!takeValue(argc, argv, index, argument, "--models-dir", value, error)) {
                return false;
            }
            options.models_dir = value;
            continue;
        }
        if (argument == "--timeout-ms" || argument.rfind("--timeout-ms=", 0) == 0 ||
            argument == "--timeout_ms" || argument.rfind("--timeout_ms=", 0) == 0) {
            const std::string name = argument.rfind("--timeout_ms", 0) == 0 ? "--timeout_ms" : "--timeout-ms";
            if (!takeValue(argc, argv, index, argument, name, value, error)) {
                return false;
            }
            long parsed = 0;
            if (!parseInt(value, parsed) || parsed < 100 || parsed > 60000) {
                error = "invalid timeout value";
                return false;
            }
            options.timeout_ms = static_cast<int>(parsed);
            continue;
        }
        if (argument == "--samples" || argument.rfind("--samples=", 0) == 0) {
            if (!takeValue(argc, argv, index, argument, "--samples", value, error)) {
                return false;
            }
            long parsed = 0;
            if (!parseInt(value, parsed) || parsed < 1 || parsed > 30) {
                error = "invalid samples value";
                return false;
            }
            options.samples = static_cast<int>(parsed);
            continue;
        }
        if (argument == "--threshold" || argument.rfind("--threshold=", 0) == 0) {
            if (!takeValue(argc, argv, index, argument, "--threshold", value, error)) {
                return false;
            }
            double parsed = 0.0;
            if (!parseDouble(value, parsed) || parsed < 0.0 || parsed > 1.0) {
                error = "invalid threshold value";
                return false;
            }
            options.threshold = parsed;
            continue;
        }

        error = "unknown option: " + argument;
        return false;
    }

    if (options.command.empty()) {
        options.command = "help";
    }
    if (!options.help && options.command != "help" && options.user.empty()) {
        error = "--user is required";
        return false;
    }
    return true;
}

void logToStderr(const std::string& message, bool debug) {
    if (!debug && message.find("skip") != std::string::npos) {
        return;
    }
    std::cerr << "faceid: " << message << '\n';
}

bool userExists(const std::string& username) {
    return ::getpwnam(username.c_str()) != nullptr;
}

int runEnroll(const CliOptions& options) {
    faceid::FaceConfig config;
    config.device = options.device;
    config.models_dir = options.models_dir;
    config.timeout_ms = options.timeout_ms > 0 ? options.timeout_ms : 20000;
    config.samples = options.samples > 0 ? options.samples : 8;
    config.threshold = options.threshold;
    config.debug = options.debug;

    if (config.samples < 3) {
        std::cerr << "faceid: enrollment requires at least 3 samples\n";
        return 1;
    }

    faceid::FaceEngine engine(config);
    engine.setLogger([debug = options.debug](const std::string& message) { logToStderr(message, debug); });

    std::string error;
    if (!engine.initialize(error)) {
        std::cerr << "faceid: " << error << '\n';
        return 1;
    }

    std::cerr << "faceid: enrolling " << options.user << ", look directly at the camera\n";
    faceid::EnrollResult result;
    if (!engine.enroll(config.samples, result)) {
        std::cerr << "faceid: enrollment failed: " << result.reason << '\n';
        return 1;
    }

    faceid::TemplateStorage storage;
    const faceid::StorageResult saved = storage.save(options.user, result.embedding, result.samples_used);
    if (!saved.ok()) {
        std::cerr << "faceid: cannot save template: " << saved.message << '\n';
        return 1;
    }

    std::cerr << "faceid: enrollment complete, used " << result.samples_used << " samples\n";
    std::cerr << "faceid: template saved to " << storage.pathFor(options.user) << '\n';
    return 0;
}

int runVerify(const CliOptions& options) {
    faceid::TemplateStorage storage;
    faceid::Embedding reference;
    const faceid::StorageResult loaded = storage.load(options.user, reference);
    if (!loaded.ok()) {
        std::cerr << "faceid: cannot load template: " << loaded.message << '\n';
        return 1;
    }

    faceid::FaceConfig config;
    config.device = options.device;
    config.models_dir = options.models_dir;
    config.timeout_ms = options.timeout_ms > 0 ? options.timeout_ms : 5000;
    config.samples = options.samples > 0 ? options.samples : 3;
    config.threshold = options.threshold;
    config.debug = options.debug;

    faceid::FaceEngine engine(config);
    engine.setLogger([debug = options.debug](const std::string& message) { logToStderr(message, debug); });

    std::string error;
    if (!engine.initialize(error)) {
        std::cerr << "faceid: " << error << '\n';
        return 1;
    }

    faceid::MatchResult result;
    const bool matched = engine.verify(reference, result);
    if (result.best_score >= 0.0) {
        std::cerr << "faceid: best similarity " << std::fixed << std::setprecision(4) << result.best_score
                  << " (threshold " << config.threshold << ")\n";
    }
    if (!matched) {
        std::cerr << "faceid: verification failed: " << result.reason << '\n';
        return 1;
    }
    std::cerr << "faceid: verification succeeded\n";
    return 0;
}

int runRemove(const CliOptions& options) {
    faceid::TemplateStorage storage;
    const faceid::StorageResult removed = storage.remove(options.user);
    if (!removed.ok()) {
        std::cerr << "faceid: cannot remove template: " << removed.message << '\n';
        return 1;
    }
    std::cerr << "faceid: template removed for " << options.user << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const char* program = argc > 0 && argv[0] != nullptr ? argv[0] : "faceid-ctl";

    CliOptions options;
    std::string error;
    if (!parseArguments(argc, argv, options, error)) {
        std::cerr << "faceid: " << error << '\n';
        printUsage(program);
        return 2;
    }
    if (options.help || options.command == "help") {
        printUsage(program);
        return 0;
    }

    if (::geteuid() != 0) {
        std::cerr << "faceid: this utility must be run as root\n";
        return 1;
    }

    if (options.command == "enroll" || options.command == "verify") {
        if (!userExists(options.user)) {
            std::cerr << "faceid: unknown local user: " << options.user << '\n';
            return 1;
        }
    } else if (!faceid::TemplateStorage::validUsername(options.user)) {
        std::cerr << "faceid: invalid username\n";
        return 1;
    }

    try {
        if (options.command == "enroll") {
            return runEnroll(options);
        }
        if (options.command == "verify") {
            return runVerify(options);
        }
        if (options.command == "remove") {
            return runRemove(options);
        }
    } catch (const std::exception& exception) {
        std::cerr << "faceid: unexpected error: " << exception.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "faceid: unexpected unknown error\n";
        return 1;
    }

    std::cerr << "faceid: unknown command: " << options.command << '\n';
    printUsage(program);
    return 2;
}
