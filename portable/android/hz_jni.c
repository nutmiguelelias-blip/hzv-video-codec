/*
 * hz_jni.c - Minimal JNI bridge for libhz on Android
 *
 * Package: com.hzv.libhz.HzNative
 * License: Apache-2.0
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "hz_portable.h"

#ifdef HZ_HAVE_HZA
#include "hza.h"
#endif

#ifdef HZ_HAVE_HZV
#include "hzv.h"
#endif

#include <jni.h>

JNIEXPORT jstring JNICALL
Java_com_hzv_libhz_HzNative_nativeVersion(JNIEnv *env, jclass cls)
{
    (void)cls;
    return (*env)->NewStringUTF(env, HZ_VERSION_STR);
}

JNIEXPORT jint JNICALL
Java_com_hzv_libhz_HzNative_nativeSelftest(JNIEnv *env, jclass cls)
{
    (void)env;
    (void)cls;
    return (jint)hz_portable_selftest();
}

JNIEXPORT jboolean JNICALL
Java_com_hzv_libhz_HzNative_nativeHasAudio(JNIEnv *env, jclass cls)
{
    (void)env;
    (void)cls;
#ifdef HZ_HAVE_HZA
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jboolean JNICALL
Java_com_hzv_libhz_HzNative_nativeHasVideo(JNIEnv *env, jclass cls)
{
    (void)env;
    (void)cls;
#ifdef HZ_HAVE_HZV
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jint JNICALL
Java_com_hzv_libhz_HzNative_nativeCrc32(JNIEnv *env, jclass cls, jbyteArray data)
{
    jsize len;
    jbyte *ptr;
    uint32_t crc;
    (void)cls;
    if (!data) {
        return 0;
    }
    len = (*env)->GetArrayLength(env, data);
    ptr = (*env)->GetByteArrayElements(env, data, NULL);
    if (!ptr) {
        return 0;
    }
    crc = hz_crc32((const uint8_t *)ptr, (size_t)len);
    (*env)->ReleaseByteArrayElements(env, data, ptr, JNI_ABORT);
    return (jint)crc;
}
