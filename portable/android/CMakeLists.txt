cmake_minimum_required(VERSION 3.18)
project(libhz_android VERSION 2.0.0 LANGUAGES C)

# Android NDK CMake build for libhz + minimal JNI wrapper.
# Supported ABIs: arm64-v8a, armeabi-v7a, x86_64
#
# Example invocation:
#   cmake -S portable/android -B build-android-arm64 \
#     -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
#     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(HZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")

set(HZ_SOURCES
    "${HZ_ROOT}/src/hz_common.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/hz_jni.c"
)

set(HZ_DEFS HZ_NO_THREADS)

if(EXISTS "${HZ_ROOT}/include/hza.h")
    file(GLOB HZA_SRCS CONFIGURE_DEPENDS "${HZ_ROOT}/src/hza_*.c")
    if(HZA_SRCS)
        list(APPEND HZ_SOURCES ${HZA_SRCS})
        list(APPEND HZ_DEFS HZ_HAVE_HZA HZV_ENABLE_HZA)
    endif()
endif()

if(EXISTS "${HZ_ROOT}/include/hzv.h")
    file(GLOB HZV_SRCS CONFIGURE_DEPENDS "${HZ_ROOT}/src/hzv_*.c")
    if(HZV_SRCS)
        list(APPEND HZ_SOURCES ${HZV_SRCS})
        list(APPEND HZ_DEFS HZ_HAVE_HZV)
    endif()
endif()

add_library(hz_jni SHARED ${HZ_SOURCES})
target_include_directories(hz_jni PRIVATE "${HZ_ROOT}/include")
target_compile_definitions(hz_jni PRIVATE ${HZ_DEFS})
target_compile_options(hz_jni PRIVATE
    -O2 -Wall -Wextra -Wpedantic -Werror
    -ffp-contract=off
)
target_link_libraries(hz_jni PRIVATE m log)

# Enable 16 KB page alignment on Android 15+ arm64-v8a / x86_64
if(ANDROID_ABI STREQUAL "arm64-v8a" OR ANDROID_ABI STREQUAL "x86_64")
    target_link_options(hz_jni PRIVATE "-Wl,-z,max-page-size=16384")
endif()
