# Maintainer: pam-faceid contributors

pkgname=pam-faceid
pkgver=1.0.0
pkgrel=1
pkgdesc="Face recognition PAM module using OpenCV YuNet and SFace"
arch=('x86_64')
license=('MIT')
depends=('opencv' 'pam' 'gcc-libs')
makedepends=('cmake' 'pkgconf')
source=(
    "face_detection_yunet_2023mar.onnx::https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    "face_recognition_sface_2021dec.onnx::https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)
sha256sums=('8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
            '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79')

build() {
    cd "$srcdir"
    rm -rf source-tree
    mkdir -p source-tree/models
    cp -a \
        "$startdir/CMakeLists.txt" \
        "$startdir/LICENSE" \
        "$startdir/README.md" \
        "$startdir/src" \
        "$startdir/scripts" \
        "$startdir/examples" \
        source-tree/
    install -m0644 face_detection_yunet_2023mar.onnx source-tree/models/
    install -m0644 face_recognition_sface_2021dec.onnx source-tree/models/

    cmake -S source-tree -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr
    cmake --build build -j"$(nproc)"
}

package() {
    cd "$srcdir"
    DESTDIR="$pkgdir" cmake --install build
    install -d -m0700 "$pkgdir/var/lib/pam-faceid"
}
