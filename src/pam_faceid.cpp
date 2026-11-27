#include "face_engine.hpp"
#include "storage.hpp"

#include <security/pam_appl.h>
#include <security/pam_ext.h>
#include <security/pam_modules.h>
#include <security/pam_modutil.h>
#include <syslog.h>

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace {

struct ModuleOptions {
    std::string device = "auto";
    std::string models_dir = "/usr/share/pam-faceid/models";
    int timeout_ms = 3000;
    int samples = 3;
    double threshold = 0.363;
    bool debug = false;
    bool missing_template_ignore = true;
};

bool parseInteger(const std::string& text, long& value) {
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

ModuleOptions parseOptions(int argc, const char** argv, std::vector<std::string>& warnings) {
    ModuleOptions options;
    for (int index = 0; index < argc; ++index) {
        const std::string argument = argv[index] != nullptr ? argv[index] : "";
        if (argument.empty()) {
            continue;
        }
        if (argument == "debug") {
            options.debug = true;
            continue;
        }

        const std::size_t separator = argument.find('=');
        if (separator == std::string::npos) {
            warnings.push_back("unknown option: " + argument);
            continue;
        }
        const std::string key = argument.substr(0, separator);
        const std::string value = argument.substr(separator + 1);

        if (key == "device") {
            if (value.empty()) {
                warnings.push_back("empty device option ignored");
            } else {
                options.device = value;
            }
        } else if (key == "models_dir") {
            if (value.empty()) {
                warnings.push_back("empty models_dir option ignored");
            } else {
                options.models_dir = value;
            }
        } else if (key == "timeout_ms") {
            long parsed = 0;
            if (parseInteger(value, parsed) && parsed >= 100 && parsed <= 60000) {
                options.timeout_ms = static_cast<int>(parsed);
            } else {
                warnings.push_back("invalid timeout_ms option ignored");
            }
        } else if (key == "samples") {
            long parsed = 0;
            if (parseInteger(value, parsed) && parsed >= 1 && parsed <= 30) {
                options.samples = static_cast<int>(parsed);
            } else {
                warnings.push_back("invalid samples option ignored");
            }
        } else if (key == "threshold") {
            double parsed = 0.0;
            if (parseDouble(value, parsed) && parsed >= 0.0 && parsed <= 1.0) {
                options.threshold = parsed;
            } else {
                warnings.push_back("invalid threshold option ignored");
            }
        } else if (key == "missing_template") {
            if (value == "ignore") {
                options.missing_template_ignore = true;
            } else if (value == "fail") {
                options.missing_template_ignore = false;
            } else {
                warnings.push_back("invalid missing_template option ignored");
            }
        } else {
            warnings.push_back("unknown option: " + key);
        }
    }
    return options;
}

int authenticate(pam_handle_t* pamh, int argc, const char** argv) {
    std::vector<std::string> warnings;
    ModuleOptions options = parseOptions(argc, argv, warnings);
    for (const auto& warning : warnings) {
        pam_syslog(pamh, LOG_WARNING, "pam_faceid: %s", warning.c_str());
    }

    const char* user = nullptr;
    const int user_result = pam_get_user(pamh, &user, nullptr);
    if (user_result != PAM_SUCCESS) {
        pam_syslog(pamh, LOG_ERR, "pam_faceid: cannot determine username");
        return user_result;
    }
    if (user == nullptr || *user == '\0') {
        pam_syslog(pamh, LOG_ERR, "pam_faceid: empty username");
        return PAM_USER_UNKNOWN;
    }
    const std::string username(user);

    if (pam_modutil_getpwnam(pamh, username.c_str()) == nullptr) {
        if (options.debug) {
            pam_syslog(pamh, LOG_DEBUG, "pam_faceid: unknown local user %s", username.c_str());
        }
        return PAM_USER_UNKNOWN;
    }

    faceid::TemplateStorage storage;
    faceid::Embedding reference;
    const faceid::StorageResult loaded = storage.load(username, reference);
    if (loaded.status == faceid::StorageStatus::NotFound) {
        if (options.debug) {
            pam_syslog(pamh, LOG_DEBUG, "pam_faceid: no face template for user %s", username.c_str());
        }
        return options.missing_template_ignore ? PAM_IGNORE : PAM_AUTH_ERR;
    }
    if (loaded.status == faceid::StorageStatus::InvalidUser) {
        pam_syslog(pamh, LOG_WARNING, "pam_faceid: invalid username for template lookup");
        return PAM_USER_UNKNOWN;
    }
    if (!loaded.ok()) {
        pam_syslog(pamh, LOG_WARNING, "pam_faceid: cannot load template for user %s: %s", username.c_str(),
                   loaded.message.c_str());
        return PAM_AUTH_ERR;
    }

    faceid::FaceConfig config;
    config.device = options.device;
    config.models_dir = options.models_dir;
    config.timeout_ms = options.timeout_ms;
    config.samples = options.samples;
    config.threshold = options.threshold;
    config.debug = options.debug;

    faceid::FaceEngine engine(config);
    if (options.debug) {
        engine.setLogger([pamh](const std::string& message) {
            pam_syslog(pamh, LOG_DEBUG, "pam_faceid: %s", message.c_str());
        });
    }

    std::string error;
    if (!engine.initialize(error)) {
        pam_syslog(pamh, LOG_ERR, "pam_faceid: initialization failed: %s", error.c_str());
        return PAM_AUTH_ERR;
    }

    faceid::MatchResult result;
    if (!engine.verify(reference, result)) {
        pam_syslog(pamh, LOG_NOTICE, "pam_faceid: face authentication failed for user %s: %s", username.c_str(),
                   result.reason.c_str());
        return PAM_AUTH_ERR;
    }

    pam_syslog(pamh, LOG_INFO, "pam_faceid: face authentication succeeded for user %s", username.c_str());
    return PAM_SUCCESS;
}

} 

extern "C" int pam_sm_authenticate(pam_handle_t* pamh, int flags, int argc, const char** argv) {
    (void)flags;
    try {
        return authenticate(pamh, argc, argv);
    } catch (const std::exception& exception) {
        pam_syslog(pamh, LOG_ERR, "pam_faceid: unexpected error: %s", exception.what());
        return PAM_AUTH_ERR;
    } catch (...) {
        pam_syslog(pamh, LOG_ERR, "pam_faceid: unexpected unknown error");
        return PAM_AUTH_ERR;
    }
}

extern "C" int pam_sm_setcred(pam_handle_t* pamh, int flags, int argc, const char** argv) {
    (void)pamh;
    (void)flags;
    (void)argc;
    (void)argv;
    return PAM_SUCCESS;
}
