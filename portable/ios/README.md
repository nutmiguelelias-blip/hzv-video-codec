# iOS build (`libhz.a` / `libhz.xcframework`)

Xcode is not installed on this Windows host, so iOS binaries cannot be linked
or signed here. On macOS with Xcode Command Line Tools installed:

```sh
# 1. Device (arm64)
cmake -S portable -B build-ios-arm64 \
  -DCMAKE_TOOLCHAIN_FILE=portable/ios/toolchain-ios.cmake \
  -DHZ_IOS_PLATFORM=OS64 \
  -DHZ_BUILD_CLI=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-ios-arm64

# 2. Simulator (arm64)
cmake -S portable -B build-ios-sim-arm64 \
  -DCMAKE_TOOLCHAIN_FILE=portable/ios/toolchain-ios.cmake \
  -DHZ_IOS_PLATFORM=SIMULATORARM64 \
  -DHZ_BUILD_CLI=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-ios-sim-arm64

# 3. Bundle XCFramework
xcodebuild -create-xcframework \
  -library build-ios-arm64/libhz.a -headers portable/include \
  -library build-ios-sim-arm64/libhz.a -headers portable/include \
  -output libhz.xcframework
```

Important: keep `-ffp-contract=off` enabled in Xcode build settings if adding
the `.c` files directly to an app target, to preserve bit-exact FP rounding.
