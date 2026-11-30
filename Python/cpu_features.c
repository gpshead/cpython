/* Run-time detection of the CPU features in pycore_cpu_features.h. */

#include "Python.h"
#include "pycore_cpu_features.h"

#ifdef _Py_CPU_FEATURES_NEED_DETECTION

#ifdef _MSC_VER
#  include <intrin.h>               // __cpuidex()
#  ifndef __clang__
#    include <immintrin.h>          // _xgetbv()
#  endif
#else
#  include <cpuid.h>                // __cpuid_count()
#endif

struct _Py_cpu_feature_flags _Py_cpu_features;

// CPUID leaf 1, ECX
#define CPUID_1_ECX_SSSE3 (1U << 9)
#define CPUID_1_ECX_OSXSAVE (1U << 27)
#define CPUID_1_ECX_AVX (1U << 28)
// CPUID leaf 7, EBX
#define CPUID_7_EBX_AVX2 (1U << 5)
// XCR0: the operating system saves the XMM and the YMM registers
#define XCR0_SSE_AVX 0x6

// Store EAX, EBX, ECX and EDX for the given leaf, subleaf 0.
static void
cpuid(uint32_t leaf, uint32_t regs[4])
{
#ifdef _MSC_VER
    int info[4];
    __cpuidex(info, (int)leaf, 0);
    for (int i = 0; i < 4; i++) {
        regs[i] = (uint32_t)info[i];
    }
#else
    __cpuid_count(leaf, 0, regs[0], regs[1], regs[2], regs[3]);
#endif
}

// Read XCR0.  This is an illegal instruction unless CPUID reports OSXSAVE.
static uint64_t
xgetbv0(void)
{
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    // _xgetbv() would need the xsave target feature enabled, and at least
    // GCC 8.2 or Clang 9.
    uint32_t eax, edx;
    __asm__("xgetbv" : "=a" (eax), "=d" (edx) : "c" (0));
    return ((uint64_t)edx << 32) | eax;
#endif
}

#endif  // _Py_CPU_FEATURES_NEED_DETECTION

void
_Py_cpu_features_init(void)
{
#ifdef _Py_CPU_FEATURES_NEED_DETECTION
    struct _Py_cpu_feature_flags features = {0};
    uint32_t regs[4];

    cpuid(0, regs);
    uint32_t max_leaf = regs[0];
    cpuid(1, regs);
    uint32_t ecx1 = regs[2];

    features.ssse3 = (ecx1 & CPUID_1_ECX_SSSE3) != 0;

    // AVX2 uses the YMM registers, which the operating system has to save
    // on a context switch.  It says that it does so in XCR0.
    const uint32_t osxsave_avx = CPUID_1_ECX_OSXSAVE | CPUID_1_ECX_AVX;
    if (max_leaf >= 7
        && (ecx1 & osxsave_avx) == osxsave_avx
        && (xgetbv0() & XCR0_SSE_AVX) == XCR0_SSE_AVX)
    {
        cpuid(7, regs);
        features.avx2 = (regs[1] & CPUID_7_EBX_AVX2) != 0;
    }

    _Py_cpu_features = features;
#endif
}
