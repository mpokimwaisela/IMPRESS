#pragma once

#include <immintrin.h>

inline float ComputeL2Sqr(const float *a, const float *b, int d)
{
#if defined(__AVX__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= d; i += 8) {
        const __m256 av = _mm256_loadu_ps(a + i);
        const __m256 bv = _mm256_loadu_ps(b + i);
        const __m256 diff = _mm256_sub_ps(av, bv);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(diff, diff, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
#endif
    }

    __m128 low = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    for (; i < d; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
#endif
}

inline float ComputeInnerProduct(const float *a, const float *b, int d)
{
    float sum = 0.0f;
    for (int i = 0; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
