# Android NDK build (`libhz_jni.so`)

Not executed on this Windows build host (Android NDK is not installed here).
For Android cross-compilation check of the pure C library without NDK, see
`portable/tests/PORTABLE-MATRIX.json` (`aarch64-linux-android` compiled via Zig).

## Build with Android NDK + CMake

```sh
for ABI in arm64-v8a armeabi-v7a x86_64; do
  cmake -S portable/android -B "build-android-$ABI" \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI="$ABI" \
    -DANDROID_PLATFORM=android-24 \
    -DCMAKE_BUILD_TYPE=Release
  cmake --build "build-android-$ABI" -j
done
```

Outputs `libhz_jni.so` for each ABI (`arm64-v8a` and `x86_64` linked with
16 KB page alignment `-Wl,-z,max-page-size=16384`).

Copy `HzNative.java` into your Android app under `src/main/java/com/hzv/libhz/`.
