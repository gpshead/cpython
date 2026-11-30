#ifndef Py_INTERNAL_CPU_FEATURES_H
#define Py_INTERNAL_CPU_FEATURES_H
#ifdef __cplusplus
extern "C" {
#endif

#ifndef Py_BUILD_CORE
#  error "this header requires Py_BUILD_CORE define"
#endif

/* CPU features that code in this tree chooses between at run time.
 *
 * For a feature F:
 *
 * _Py_CPU_HAS_F()
 *     True if the running CPU and operating system can execute code that
 *     uses F.  This is the constant 1 when the build already targets CPUs
 *     that have F, and a test of _Py_cpu_features otherwise.  The macro is
 *     defined only where code using F can be compiled.
 *
 * _Py_CPU_TARGET_F
 *     Function attribute that lets the compiler emit F in a build that does
 *     not target it.  Put it on each function that uses F intrinsics.
 *
 * For example:
 *
 *     #ifdef _Py_CPU_HAS_AVX2
 *     #  include <immintrin.h>
 *
 *     _Py_CPU_TARGET_AVX2 static void
 *     frobnicate_avx2(char *data, Py_ssize_t len)
 *     {
 *         ...
 *     }
 *     #endif
 *
 *     static void
 *     frobnicate(char *data, Py_ssize_t len)
 *     {
 *     #ifdef _Py_CPU_HAS_AVX2
 *         if (_Py_CPU_HAS_AVX2()) {
 *             frobnicate_avx2(data, len);
 *             return;
 *         }
 *     #endif
 *         ...
 *     }
 *
 * This is deliberately not a catalog of CPU features.  A feature belongs
 * here only if code inside CPython uses it, or is expected to, in a way that
 * is worth maintaining.  A feature that an architecture always has, such as
 * SSE2 on x86-64 or NEON on AArch64, needs no entry: test the architecture
 * instead.
 */

#if (defined(__x86_64__) && defined(__GNUC__)) \
    || (defined(_M_X64) && !defined(_M_ARM64EC))

// MSVC accepts every intrinsic whatever its /arch option is.
#  if defined(__GNUC__) || defined(__clang__)
#    define _Py_CPU_TARGET(FEATURE) __attribute__((target(FEATURE)))
#  else
#    define _Py_CPU_TARGET(FEATURE)
#  endif

// SSSE3 is part of x86-64-v2.  MSVC has no macro for it, but /arch:AVX
// implies it.
#  if defined(__SSSE3__) || defined(__AVX__)
#    define _Py_CPU_HAS_SSSE3() 1
#    define _Py_CPU_TARGET_SSSE3
#  else
#    define _Py_CPU_HAS_SSSE3() (_Py_cpu_features.ssse3)
#    define _Py_CPU_TARGET_SSSE3 _Py_CPU_TARGET("ssse3")
#    define _Py_CPU_FEATURES_NEED_DETECTION 1
#  endif

// AVX2 is part of x86-64-v3.
#  ifdef __AVX2__
#    define _Py_CPU_HAS_AVX2() 1
#    define _Py_CPU_TARGET_AVX2
#  else
#    define _Py_CPU_HAS_AVX2() (_Py_cpu_features.avx2)
#    define _Py_CPU_TARGET_AVX2 _Py_CPU_TARGET("avx2")
#    define _Py_CPU_FEATURES_NEED_DETECTION 1
#  endif

#endif

// Defined above by each feature that the build does not already target.
#ifdef _Py_CPU_FEATURES_NEED_DETECTION
struct _Py_cpu_feature_flags {
    unsigned int ssse3:1;
    unsigned int avx2:1;
};

// Set by _Py_cpu_features_init() and never changed afterwards.  It is zero
// until then, which selects code that needs none of the features.
PyAPI_DATA(struct _Py_cpu_feature_flags) _Py_cpu_features;
#endif

// Called once, when the runtime is first initialized.
extern void _Py_cpu_features_init(void);

#ifdef __cplusplus
}
#endif
#endif /* !Py_INTERNAL_CPU_FEATURES_H */
