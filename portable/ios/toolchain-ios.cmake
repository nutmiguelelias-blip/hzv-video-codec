# Minimal CMake toolchain for iOS (device arm64 or simulator arm64/x86_64)
# Usage:
#   cmake -S portable -B build-ios-arm64 \
#     -DCMAKE_TOOLCHAIN_FILE=portable/ios/toolchain-ios.cmake \
#     -DHZ_IOS_PLATFORM=OS64 \
#     -DHZ_BUILD_CLI=OFF
#
# Supported HZ_IOS_PLATFORM values:
#   OS64             -> iphoneos (arm64)
#   SIMULATORARM64   -> iphonesimulator (arm64)
#   SIMULATOR64      -> iphonesimulator (x86_64)

set(CMAKE_SYSTEM_NAME iOS)
set(CMAKE_OSX_DEPLOYMENT_TARGET "13.0" CACHE STRING "Minimum iOS deployment target")

if(NOT DEFINED HZ_IOS_PLATFORM)
    set(HZ_IOS_PLATFORM "OS64" CACHE STRING "iOS platform target")
endif()

if(HZ_IOS_PLATFORM STREQUAL "OS64")
    set(CMAKE_OSX_SYSROOT "iphoneos")
    set(CMAKE_OSX_ARCHITECTURES "arm64")
elseif(HZ_IOS_PLATFORM STREQUAL "SIMULATORARM64")
    set(CMAKE_OSX_SYSROOT "iphonesimulator")
    set(CMAKE_OSX_ARCHITECTURES "arm64")
elseif(HZ_IOS_PLATFORM STREQUAL "SIMULATOR64")
    set(CMAKE_OSX_SYSROOT "iphonesimulator")
    set(CMAKE_OSX_ARCHITECTURES "x86_64")
else()
    message(FATAL_ERROR "Unsupported HZ_IOS_PLATFORM: ${HZ_IOS_PLATFORM}")
endif()

set(CMAKE_C_FLAGS_INIT "-std=c99 -O2 -ffp-contract=off -DHZ_NO_THREADS")
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
