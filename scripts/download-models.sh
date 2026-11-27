#!/usr/bin/env bash
set -euo pipefail

DESTINATION="${1:-/usr/share/pam-faceid/models}"
BASE_URL="https://github.com/opencv/opencv_zoo/raw/main/models"

if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required" >&2
    exit 1
fi

install -d -m 0755 "$DESTINATION"

download_model() {
    local filename="$1"
    local url="$2"
    local expected_sha256="$3"
    local temporary="${DESTINATION}/.${filename}.tmp.$$"

    echo "Downloading ${filename}"
    curl --fail --location --retry 3 --silent --show-error \
        --output "$temporary" "$url"
    local actual_sha256
    actual_sha256="$(sha256sum "$temporary" | cut -d' ' -f1)"
    if [[ "$actual_sha256" != "$expected_sha256" ]]; then
        rm -f "$temporary"
        echo "Checksum mismatch for ${filename}" >&2
        exit 1
    fi
    chmod 0644 "$temporary"
    mv -f "$temporary" "${DESTINATION}/${filename}"
}

download_model "face_detection_yunet_2023mar.onnx" \
    "${BASE_URL}/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
download_model "face_recognition_sface_2021dec.onnx" \
    "${BASE_URL}/face_recognition_sface/face_recognition_sface_2021dec.onnx" \
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"

echo "Models installed in ${DESTINATION}"
