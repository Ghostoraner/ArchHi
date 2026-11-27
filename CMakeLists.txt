cmake_minimum_required(VERSION 3.20)

project(pam-faceid VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio objdetect)
if(DEFINED OpenCV_VERSION AND OpenCV_VERSION VERSION_LESS 4.5)
    message(FATAL_ERROR "OpenCV 4.5 or newer is required, found ${OpenCV_VERSION}")
endif()

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PAM QUIET pam)
endif()
if(NOT PAM_FOUND)
    find_path(PAM_INCLUDE_DIR security/pam_appl.h)
    find_library(PAM_LIBRARY NAMES pam)
    if(NOT PAM_INCLUDE_DIR OR NOT PAM_LIBRARY)
        message(FATAL_ERROR "libpam headers or library were not found")
    endif()
    set(PAM_INCLUDE_DIRS ${PAM_INCLUDE_DIR})
    set(PAM_LIBRARIES ${PAM_LIBRARY})
endif()

add_compile_options(-Wall -Wextra -Wpedantic)

add_library(faceid_core STATIC
    src/face_engine.cpp
    src/storage.cpp
)
target_include_directories(faceid_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(faceid_core PUBLIC ${OpenCV_LIBS})

add_library(pam_faceid MODULE src/pam_faceid.cpp)
target_include_directories(pam_faceid PRIVATE ${PAM_INCLUDE_DIRS})
target_link_libraries(pam_faceid PRIVATE faceid_core ${PAM_LIBRARIES})
set_target_properties(pam_faceid PROPERTIES PREFIX "" OUTPUT_NAME "pam_faceid")

add_executable(faceid-ctl src/cli_main.cpp)
target_link_libraries(faceid-ctl PRIVATE faceid_core)

add_executable(faceid-enroll src/cli_main.cpp)
target_compile_definitions(faceid-enroll PRIVATE FACEID_ENROLL=1)
target_link_libraries(faceid-enroll PRIVATE faceid_core)

install(TARGETS pam_faceid
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/security
)
install(TARGETS faceid-ctl faceid-enroll
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(PROGRAMS scripts/download-models.sh
    DESTINATION ${CMAKE_INSTALL_DATADIR}/pam-faceid/scripts
)
install(DIRECTORY models/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/pam-faceid/models
    OPTIONAL
)
install(FILES examples/pam.d/sudo
    DESTINATION ${CMAKE_INSTALL_DATADIR}/pam-faceid/examples
)
install(FILES README.md LICENSE
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
)
