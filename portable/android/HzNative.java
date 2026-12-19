package com.hzv.libhz;

/**
 * Minimal JNI wrapper for portable C99 libhz (HZA2 / HZV).
 * License: Apache-2.0
 */
public final class HzNative {
    static {
        System.loadLibrary("hz_jni");
    }

    private HzNative() {}

    public static native String nativeVersion();
    public static native int nativeSelftest();
    public static native boolean nativeHasAudio();
    public static native boolean nativeHasVideo();
    public static native int nativeCrc32(byte[] data);
}
