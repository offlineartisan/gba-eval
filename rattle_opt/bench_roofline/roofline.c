// SPDX-License-Identifier: MIT
// Zen 4 (AMD Ryzen 9 7900X3D) Hardware Roofline Microbenchmark
// Measures L1d/L2/L3/DRAM sequential bandwidth (read, write, read+write, 2R),
// multi-core DRAM bandwidth (1, 2, 4, 6, 12 threads), LUT gather throughput
// (128 B vs 128 KiB vs AVX-512 vpermi2ps), and AVX2/AVX-512 FMA/ALU peak.

#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rdtscp_u64(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

static void *alloc_aligned64(size_t bytes) {
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0 || !p) {
        fprintf(stderr, "posix_memalign(%zu) failed\n", bytes);
        exit(1);
    }
    memset(p, 0x5A, bytes);
    return p;
}

// ── 1. Sequential Bandwidth Kernels (AVX-512, 4x unrolled = 256 B/iter) ──

static __attribute__((noinline)) uint64_t bw_read_avx512(const uint8_t *src, size_t bytes, int iters) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();
    size_t n256 = bytes / 256;
    for (int it = 0; it < iters; it++) {
        const __m512i *p = (const __m512i *)src;
        for (size_t i = 0; i < n256; i++) {
            a0 = _mm512_add_epi64(a0, _mm512_load_si512(p + 0));
            a1 = _mm512_add_epi64(a1, _mm512_load_si512(p + 1));
            a2 = _mm512_add_epi64(a2, _mm512_load_si512(p + 2));
            a3 = _mm512_add_epi64(a3, _mm512_load_si512(p + 3));
            p += 4;
        }
        asm volatile("" : "+v"(a0) : : "memory");
    }
    __m512i s = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
    uint64_t tmp[8];
    _mm512_storeu_si512(tmp, s);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

static __attribute__((noinline)) void bw_write_avx512(uint8_t *dst, size_t bytes, int iters) {
    __m512i v0 = _mm512_set1_epi64(0x1122334455667788ULL);
    __m512i v1 = _mm512_set1_epi64(0x99AABBCCDDEEFF00ULL);
    size_t n256 = bytes / 256;
    for (int it = 0; it < iters; it++) {
        __m512i *p = (__m512i *)dst;
        for (size_t i = 0; i < n256; i++) {
            _mm512_store_si512(p + 0, v0);
            _mm512_store_si512(p + 1, v1);
            _mm512_store_si512(p + 2, v0);
            _mm512_store_si512(p + 3, v1);
            p += 4;
        }
        asm volatile("" : : "r"(dst) : "memory");
    }
}

static __attribute__((noinline)) void bw_rw_avx512(const uint8_t *src, uint8_t *dst, size_t bytes, int iters) {
    size_t n256 = bytes / 256;
    for (int it = 0; it < iters; it++) {
        const __m512i *s = (const __m512i *)src;
        __m512i *d = (__m512i *)dst;
        for (size_t i = 0; i < n256; i++) {
            __m512i v0 = _mm512_load_si512(s + 0);
            __m512i v1 = _mm512_load_si512(s + 1);
            __m512i v2 = _mm512_load_si512(s + 2);
            __m512i v3 = _mm512_load_si512(s + 3);
            _mm512_store_si512(d + 0, v0);
            _mm512_store_si512(d + 1, v1);
            _mm512_store_si512(d + 2, v2);
            _mm512_store_si512(d + 3, v3);
            s += 4;
            d += 4;
        }
        asm volatile("" : : "r"(dst) : "memory");
    }
}

// Two-stream read (matches ref_fb + cand_fb lockstep pattern)
static __attribute__((noinline)) uint64_t bw_read2_avx512(const uint8_t *a, const uint8_t *b, size_t bytes_each, int iters) {
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();
    size_t n128 = bytes_each / 128;
    for (int it = 0; it < iters; it++) {
        const __m512i *pa = (const __m512i *)a;
        const __m512i *pb = (const __m512i *)b;
        for (size_t i = 0; i < n128; i++) {
            __m512i xa0 = _mm512_load_si512(pa + 0);
            __m512i xb0 = _mm512_load_si512(pb + 0);
            __m512i xa1 = _mm512_load_si512(pa + 1);
            __m512i xb1 = _mm512_load_si512(pb + 1);
            acc0 = _mm512_xor_si512(acc0, _mm512_add_epi32(xa0, xb0));
            acc1 = _mm512_xor_si512(acc1, _mm512_add_epi32(xa1, xb1));
            pa += 2;
            pb += 2;
        }
        asm volatile("" : "+v"(acc0) : : "memory");
    }
    uint64_t tmp[8];
    _mm512_storeu_si512(tmp, _mm512_xor_si512(acc0, acc1));
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

// ── 2. Gather / LUT Benchmarks (128 B vs 128 KiB vs AVX-512 vpermi2ps) ──

static __attribute__((noinline)) float bench_scalar_lut_128b(const uint32_t *px, size_t n, const float *lr, const float *lg, const float *lb, int iters) {
    float acc = 0.0f;
    for (int it = 0; it < iters; it++) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (size_t i = 0; i < n; i += 4) {
            uint32_t p0 = px[i + 0], p1 = px[i + 1], p2 = px[i + 2], p3 = px[i + 3];
            s0 += (lr[(p0 >> 3) & 31] + lg[(p0 >> 11) & 31]) + lb[(p0 >> 19) & 31];
            s1 += (lr[(p1 >> 3) & 31] + lg[(p1 >> 11) & 31]) + lb[(p1 >> 19) & 31];
            s2 += (lr[(p2 >> 3) & 31] + lg[(p2 >> 11) & 31]) + lb[(p2 >> 19) & 31];
            s3 += (lr[(p3 >> 3) & 31] + lg[(p3 >> 11) & 31]) + lb[(p3 >> 19) & 31];
        }
        acc += (s0 + s1) + (s2 + s3);
    }
    return acc;
}

static __attribute__((noinline)) float bench_scalar_lut_128k(const uint32_t *px, size_t n, const float *lut15, int iters) {
    float acc = 0.0f;
    for (int it = 0; it < iters; it++) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (size_t i = 0; i < n; i += 4) {
            uint32_t p0 = px[i + 0], p1 = px[i + 1], p2 = px[i + 2], p3 = px[i + 3];
            uint32_t k0 = ((p0 >> 3) & 31) | (((p0 >> 11) & 31) << 5) | (((p0 >> 19) & 31) << 10);
            uint32_t k1 = ((p1 >> 3) & 31) | (((p1 >> 11) & 31) << 5) | (((p1 >> 19) & 31) << 10);
            uint32_t k2 = ((p2 >> 3) & 31) | (((p2 >> 11) & 31) << 5) | (((p2 >> 19) & 31) << 10);
            uint32_t k3 = ((p3 >> 3) & 31) | (((p3 >> 11) & 31) << 5) | (((p3 >> 19) & 31) << 10);
            s0 += lut15[k0];
            s1 += lut15[k1];
            s2 += lut15[k2];
            s3 += lut15[k3];
        }
        acc += (s0 + s1) + (s2 + s3);
    }
    return acc;
}

static __attribute__((noinline)) float bench_avx512_gather_128k(const uint32_t *px, size_t n, const float *lut15, int iters) {
    __m512i m5 = _mm512_set1_epi32(31);
    __m512 acc = _mm512_setzero_ps();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n; i += 16) {
            __m512i p = _mm512_loadu_si512(px + i);
            __m512i r = _mm512_and_si512(_mm512_srli_epi32(p, 3), m5);
            __m512i g = _mm512_and_si512(_mm512_srli_epi32(p, 11), m5);
            __m512i b = _mm512_and_si512(_mm512_srli_epi32(p, 19), m5);
            __m512i idx = _mm512_or_si512(r, _mm512_or_si512(_mm512_slli_epi32(g, 5), _mm512_slli_epi32(b, 10)));
            __m512 v = _mm512_i32gather_ps(idx, lut15, 4);
            acc = _mm512_add_ps(acc, v);
        }
    }
    return _mm512_reduce_add_ps(acc);
}

static __attribute__((noinline)) float bench_avx512_vpermi2ps_128b(const uint32_t *px, size_t n, const float *lr, const float *lg, const float *lb, int iters) {
    __m512 r_lo = _mm512_loadu_ps(lr), r_hi = _mm512_loadu_ps(lr + 16);
    __m512 g_lo = _mm512_loadu_ps(lg), g_hi = _mm512_loadu_ps(lg + 16);
    __m512 b_lo = _mm512_loadu_ps(lb), b_hi = _mm512_loadu_ps(lb + 16);
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n; i += 32) {
            __m512i p0 = _mm512_loadu_si512(px + i);
            __m512i p1 = _mm512_loadu_si512(px + i + 16);
            __m512 vr0 = _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32(p0, 3), r_hi);
            __m512 vg0 = _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32(p0, 11), g_hi);
            __m512 vb0 = _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32(p0, 19), b_hi);
            acc0 = _mm512_add_ps(acc0, _mm512_add_ps(_mm512_add_ps(vr0, vg0), vb0));

            __m512 vr1 = _mm512_permutex2var_ps(r_lo, _mm512_srli_epi32(p1, 3), r_hi);
            __m512 vg1 = _mm512_permutex2var_ps(g_lo, _mm512_srli_epi32(p1, 11), g_hi);
            __m512 vb1 = _mm512_permutex2var_ps(b_lo, _mm512_srli_epi32(p1, 19), b_hi);
            acc1 = _mm512_add_ps(acc1, _mm512_add_ps(_mm512_add_ps(vr1, vg1), vb1));
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

static __attribute__((noinline)) float bench_avx2_bitarith(const uint32_t *px, size_t n, int iters) {
    __m256i m_hi = _mm256_set1_epi32(0x00F8F8F8);
    __m256i m_lo = _mm256_set1_epi32(0x00070707);
    __m256i m_ff = _mm256_set1_epi32(0xFF);
    __m256 cr = _mm256_set1_ps(0.299f), cg = _mm256_set1_ps(0.587f), cb = _mm256_set1_ps(0.114f);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n; i += 16) {
            __m256i p0 = _mm256_loadu_si256((const __m256i *)(px + i));
            __m256i e0 = _mm256_or_si256(_mm256_and_si256(p0, m_hi), _mm256_and_si256(_mm256_srli_epi32(p0, 5), m_lo));
            __m256 r0 = _mm256_cvtepi32_ps(_mm256_and_si256(e0, m_ff));
            __m256 g0 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(e0, 8), m_ff));
            __m256 b0 = _mm256_cvtepi32_ps(_mm256_srli_epi32(e0, 16));
            __m256 y0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(cr, r0), _mm256_mul_ps(cg, g0)), _mm256_mul_ps(cb, b0));
            acc0 = _mm256_add_ps(acc0, y0);

            __m256i p1 = _mm256_loadu_si256((const __m256i *)(px + i + 8));
            __m256i e1 = _mm256_or_si256(_mm256_and_si256(p1, m_hi), _mm256_and_si256(_mm256_srli_epi32(p1, 5), m_lo));
            __m256 r1 = _mm256_cvtepi32_ps(_mm256_and_si256(e1, m_ff));
            __m256 g1 = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(e1, 8), m_ff));
            __m256 b1 = _mm256_cvtepi32_ps(_mm256_srli_epi32(e1, 16));
            __m256 y1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(cr, r1), _mm256_mul_ps(cg, g1)), _mm256_mul_ps(cb, b1));
            acc1 = _mm256_add_ps(acc1, y1);
        }
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, _mm256_add_ps(acc0, acc1));
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

static __attribute__((noinline)) float bench_avx512_bitarith(const uint32_t *px, size_t n, int iters) {
    __m512i m_hi = _mm512_set1_epi32(0x00F8F8F8);
    __m512i m_lo = _mm512_set1_epi32(0x00070707);
    __m512i m_ff = _mm512_set1_epi32(0xFF);
    __m512 cr = _mm512_set1_ps(0.299f), cg = _mm512_set1_ps(0.587f), cb = _mm512_set1_ps(0.114f);
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < n; i += 32) {
            __m512i p0 = _mm512_loadu_si512(px + i);
            __m512i e0 = _mm512_or_si512(_mm512_and_si512(p0, m_hi), _mm512_and_si512(_mm512_srli_epi32(p0, 5), m_lo));
            __m512 r0 = _mm512_cvtepi32_ps(_mm512_and_si512(e0, m_ff));
            __m512 g0 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(e0, 8), m_ff));
            __m512 b0 = _mm512_cvtepi32_ps(_mm512_srli_epi32(e0, 16));
            __m512 y0 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(cr, r0), _mm512_mul_ps(cg, g0)), _mm512_mul_ps(cb, b0));
            acc0 = _mm512_add_ps(acc0, y0);

            __m512i p1 = _mm512_loadu_si512(px + i + 16);
            __m512i e1 = _mm512_or_si512(_mm512_and_si512(p1, m_hi), _mm512_and_si512(_mm512_srli_epi32(p1, 5), m_lo));
            __m512 r1 = _mm512_cvtepi32_ps(_mm512_and_si512(e1, m_ff));
            __m512 g1 = _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(e1, 8), m_ff));
            __m512 b1 = _mm512_cvtepi32_ps(_mm512_srli_epi32(e1, 16));
            __m512 y1 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(cr, r1), _mm512_mul_ps(cg, g1)), _mm512_mul_ps(cb, b1));
            acc1 = _mm512_add_ps(acc1, y1);
        }
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
}

// Random pointer-chasing latency for 128 B vs 128 KiB
static __attribute__((noinline)) uint32_t bench_ptr_chase(const uint32_t *next, size_t steps) {
    uint32_t idx = 0;
    for (size_t i = 0; i < steps; i++) {
        idx = next[idx];
    }
    return idx;
}

// ── 3. Peak Compute Kernels (AVX2 & AVX-512 FMA / ADD / MUL) ──

static __attribute__((noinline)) float peak_fma_avx2_f32(uint64_t iters) {
    __m256 a = _mm256_set1_ps(1.000001f), b = _mm256_set1_ps(0.999999f);
    __m256 c0 = _mm256_set1_ps(1.0f), c1 = _mm256_set1_ps(2.0f), c2 = _mm256_set1_ps(3.0f), c3 = _mm256_set1_ps(4.0f);
    __m256 c4 = _mm256_set1_ps(5.0f), c5 = _mm256_set1_ps(6.0f), c6 = _mm256_set1_ps(7.0f), c7 = _mm256_set1_ps(8.0f);
    for (uint64_t i = 0; i < iters; i++) {
        c0 = _mm256_fmadd_ps(c0, a, b); c1 = _mm256_fmadd_ps(c1, a, b);
        c2 = _mm256_fmadd_ps(c2, a, b); c3 = _mm256_fmadd_ps(c3, a, b);
        c4 = _mm256_fmadd_ps(c4, a, b); c5 = _mm256_fmadd_ps(c5, a, b);
        c6 = _mm256_fmadd_ps(c6, a, b); c7 = _mm256_fmadd_ps(c7, a, b);
        asm volatile("" : "+v"(c0), "+v"(c7));
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)),
                             _mm256_add_ps(_mm256_add_ps(c4, c5), _mm256_add_ps(c6, c7)));
    float out[8];
    _mm256_storeu_ps(out, s);
    return out[0];
}

static __attribute__((noinline)) double peak_fma_avx2_f64(uint64_t iters) {
    __m256d a = _mm256_set1_pd(1.00000001), b = _mm256_set1_pd(0.99999999);
    __m256d c0 = _mm256_set1_pd(1.0), c1 = _mm256_set1_pd(2.0), c2 = _mm256_set1_pd(3.0), c3 = _mm256_set1_pd(4.0);
    __m256d c4 = _mm256_set1_pd(5.0), c5 = _mm256_set1_pd(6.0), c6 = _mm256_set1_pd(7.0), c7 = _mm256_set1_pd(8.0);
    for (uint64_t i = 0; i < iters; i++) {
        c0 = _mm256_fmadd_pd(c0, a, b); c1 = _mm256_fmadd_pd(c1, a, b);
        c2 = _mm256_fmadd_pd(c2, a, b); c3 = _mm256_fmadd_pd(c3, a, b);
        c4 = _mm256_fmadd_pd(c4, a, b); c5 = _mm256_fmadd_pd(c5, a, b);
        c6 = _mm256_fmadd_pd(c6, a, b); c7 = _mm256_fmadd_pd(c7, a, b);
        asm volatile("" : "+v"(c0), "+v"(c7));
    }
    __m256d s = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(c0, c1), _mm256_add_pd(c2, c3)),
                              _mm256_add_pd(_mm256_add_pd(c4, c5), _mm256_add_pd(c6, c7)));
    double out[4];
    _mm256_storeu_pd(out, s);
    return out[0];
}

static __attribute__((noinline)) float peak_fma_avx512_f32(uint64_t iters) {
    __m512 a = _mm512_set1_ps(1.000001f), b = _mm512_set1_ps(0.999999f);
    __m512 c0 = _mm512_set1_ps(1.0f), c1 = _mm512_set1_ps(2.0f), c2 = _mm512_set1_ps(3.0f), c3 = _mm512_set1_ps(4.0f);
    __m512 c4 = _mm512_set1_ps(5.0f), c5 = _mm512_set1_ps(6.0f), c6 = _mm512_set1_ps(7.0f), c7 = _mm512_set1_ps(8.0f);
    for (uint64_t i = 0; i < iters; i++) {
        c0 = _mm512_fmadd_ps(c0, a, b); c1 = _mm512_fmadd_ps(c1, a, b);
        c2 = _mm512_fmadd_ps(c2, a, b); c3 = _mm512_fmadd_ps(c3, a, b);
        c4 = _mm512_fmadd_ps(c4, a, b); c5 = _mm512_fmadd_ps(c5, a, b);
        c6 = _mm512_fmadd_ps(c6, a, b); c7 = _mm512_fmadd_ps(c7, a, b);
        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7));
    }
    __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)),
                             _mm512_add_ps(_mm512_add_ps(c4, c5), _mm512_add_ps(c6, c7)));
    return _mm512_reduce_add_ps(s);
}

static __attribute__((noinline)) double peak_fma_avx512_f64(uint64_t iters) {
    __m512d a = _mm512_set1_pd(1.00000001), b = _mm512_set1_pd(0.99999999);
    __m512d c0 = _mm512_set1_pd(1.0), c1 = _mm512_set1_pd(2.0), c2 = _mm512_set1_pd(3.0), c3 = _mm512_set1_pd(4.0);
    __m512d c4 = _mm512_set1_pd(5.0), c5 = _mm512_set1_pd(6.0), c6 = _mm512_set1_pd(7.0), c7 = _mm512_set1_pd(8.0);
    for (uint64_t i = 0; i < iters; i++) {
        c0 = _mm512_fmadd_pd(c0, a, b); c1 = _mm512_fmadd_pd(c1, a, b);
        c2 = _mm512_fmadd_pd(c2, a, b); c3 = _mm512_fmadd_pd(c3, a, b);
        c4 = _mm512_fmadd_pd(c4, a, b); c5 = _mm512_fmadd_pd(c5, a, b);
        c6 = _mm512_fmadd_pd(c6, a, b); c7 = _mm512_fmadd_pd(c7, a, b);
        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7));
    }
    __m512d s = _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(c0, c1), _mm512_add_pd(c2, c3)),
                              _mm512_add_pd(_mm512_add_pd(c4, c5), _mm512_add_pd(c6, c7)));
    return _mm512_reduce_add_pd(s);
}

static __attribute__((noinline)) float peak_add_avx512_f32(uint64_t iters) {
    __m512 a = _mm512_set1_ps(0.0001f);
    __m512 c0 = _mm512_set1_ps(1.0f), c1 = _mm512_set1_ps(2.0f), c2 = _mm512_set1_ps(3.0f), c3 = _mm512_set1_ps(4.0f);
    __m512 c4 = _mm512_set1_ps(5.0f), c5 = _mm512_set1_ps(6.0f), c6 = _mm512_set1_ps(7.0f), c7 = _mm512_set1_ps(8.0f);
    for (uint64_t i = 0; i < iters; i++) {
        c0 = _mm512_add_ps(c0, a); c1 = _mm512_add_ps(c1, a);
        c2 = _mm512_add_ps(c2, a); c3 = _mm512_add_ps(c3, a);
        c4 = _mm512_add_ps(c4, a); c5 = _mm512_add_ps(c5, a);
        c6 = _mm512_add_ps(c6, a); c7 = _mm512_add_ps(c7, a);
        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4), "+v"(c5), "+v"(c6), "+v"(c7));
    }
    __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)),
                             _mm512_add_ps(_mm512_add_ps(c4, c5), _mm512_add_ps(c6, c7)));
    return _mm512_reduce_add_ps(s);
}

// ── 4. Multi-Core DRAM Bandwidth Worker ──

typedef struct {
    const uint8_t *buf;
    size_t bytes;
    int iters;
    int cpu;
    pthread_barrier_t *bar;
    uint64_t sink;
} mc_arg_t;

static void *mc_read_worker(void *arg_) {
    mc_arg_t *arg = (mc_arg_t *)arg_;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(arg->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    // Warmup
    arg->sink = bw_read_avx512(arg->buf, arg->bytes, 1);
    pthread_barrier_wait(arg->bar);
    arg->sink ^= bw_read_avx512(arg->buf, arg->bytes, arg->iters);
    pthread_barrier_wait(arg->bar);
    return NULL;
}

static void run_mc_dram(void) {
    printf("\n=== Multi-Core DRAM Read Bandwidth (256 MiB total split across physical cores) ===\n");
    size_t total = 256ULL * 1024 * 1024;
    uint8_t *buf = alloc_aligned64(total);
    int threads_list[] = {1, 2, 4, 6, 12};
    for (int ti = 0; ti < 5; ti++) {
        int nt = threads_list[ti];
        size_t chunk = (total / (size_t)nt) & ~255ULL;
        int iters = 16;
        pthread_t th[12];
        mc_arg_t args[12];
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(nt + 1));
        for (int t = 0; t < nt; t++) {
            args[t].buf = buf + (size_t)t * chunk;
            args[t].bytes = chunk;
            args[t].iters = iters;
            args[t].cpu = t; // physical cores 0..11 on Ryzen 9 7900X3D
            args[t].bar = &bar;
            args[t].sink = 0;
            pthread_create(&th[t], NULL, mc_read_worker, &args[t]);
        }
        pthread_barrier_wait(&bar);
        uint64_t t0 = now_ns();
        pthread_barrier_wait(&bar);
        uint64_t t1 = now_ns();
        uint64_t sink = 0;
        for (int t = 0; t < nt; t++) {
            pthread_join(th[t], NULL);
            sink ^= args[t].sink;
        }
        pthread_barrier_destroy(&bar);
        double sec = (double)(t1 - t0) * 1e-9;
        double gb = (double)(chunk * (size_t)nt * (size_t)iters) / 1e9;
        printf("  DRAM_read_%2dT : %7.2f GB/s  (%.2f ms for %.0f MB, sink=%llx)\n",
               nt, gb / sec, sec * 1e3, gb * 1e3, (unsigned long long)(sink & 0xFFFF));
    }
    free(buf);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--multicore") == 0) {
        run_mc_dram();
        return 0;
    }

    // Calibrate TSC nominal frequency vs CLOCK_MONOTONIC_RAW
    uint64_t ns0 = now_ns(), c0 = rdtscp_u64();
    volatile uint64_t spin = 0;
    for (uint64_t i = 0; i < 100000000ULL; i++) spin += i;
    uint64_t ns1 = now_ns(), c1 = rdtscp_u64();
    double tsc_ghz = (double)(c1 - c0) / (double)(ns1 - ns0);
    printf("=== Ryzen 9 7900X3D Hardware Roofline (Pinned Core) ===\n");
    printf("TSC rate: %.3f GHz (spin=%llu)\n", tsc_ghz, (unsigned long long)(spin & 0xFF));

    // Measure effective boost frequency via 16x unrolled dependent add chain (1 cycle/add on Zen 4)
    {
        uint64_t iters = 20000000ULL;
        uint64_t a = 1;
        uint64_t t0 = now_ns(), tc0 = rdtscp_u64();
        for (uint64_t i = 0; i < iters; i++) {
            asm volatile(
                "add $1, %0; add $1, %0; add $1, %0; add $1, %0;"
                "add $1, %0; add $1, %0; add $1, %0; add $1, %0;"
                "add $1, %0; add $1, %0; add $1, %0; add $1, %0;"
                "add $1, %0; add $1, %0; add $1, %0; add $1, %0;"
                : "+r"(a));
        }
        uint64_t t1 = now_ns(), tc1 = rdtscp_u64();
        double total_adds = (double)(iters * 16ULL);
        double eff_ghz = total_adds / (double)(t1 - t0);
        printf("Effective core clock (16x dep ADD): %.3f GHz (TSC/real ratio=%.3f, a=%llu)\n\n",
               eff_ghz, (double)(tc1 - tc0) / total_adds, (unsigned long long)(a & 0xFF));
    }

    // 1. Memory Hierarchy Bandwidth
    printf("=== Sequential Memory Bandwidth (AVX-512, Single Pinned Core) ===\n");
    printf("%-16s %10s %10s %10s %10s\n", "Tier (Size)", "Read GB/s", "Write GB/s", "R+W GB/s", "2-Read GB/s");
    struct { const char *name; size_t bytes; int iters; } tiers[] = {
        {"L1d (16 KiB)",   16ULL * 1024,         200000},
        {"L2  (512 KiB)",  512ULL * 1024,        8000},
        {"L3  (32 MiB)",   32ULL * 1024 * 1024,  64},
        {"DRAM (256 MiB)", 256ULL * 1024 * 1024, 8},
    };
    volatile uint64_t sink = 0;
    for (int ti = 0; ti < 4; ti++) {
        size_t sz = tiers[ti].bytes;
        int it = tiers[ti].iters;
        uint8_t *a = alloc_aligned64(sz);
        uint8_t *b = alloc_aligned64(sz);

        // Warmup + Read
        sink ^= bw_read_avx512(a, sz, 2);
        uint64_t t0 = now_ns();
        sink ^= bw_read_avx512(a, sz, it);
        uint64_t t1 = now_ns();
        double gb_r = ((double)sz * it / 1e9) / ((double)(t1 - t0) * 1e-9);

        // Write
        bw_write_avx512(b, sz, 2);
        t0 = now_ns();
        bw_write_avx512(b, sz, it);
        t1 = now_ns();
        double gb_w = ((double)sz * it / 1e9) / ((double)(t1 - t0) * 1e-9);

        // Read + Write (for L1d/L2/L3 use half-size per buffer so total fits in tier!)
        size_t half = sz / 2;
        bw_rw_avx512(a, b, half, 2);
        t0 = now_ns();
        bw_rw_avx512(a, b, half, it);
        t1 = now_ns();
        double gb_rw = ((double)(2 * half) * it / 1e9) / ((double)(t1 - t0) * 1e-9);

        // Two-stream read (half each so total working set == sz)
        sink ^= bw_read2_avx512(a, b, half, 2);
        t0 = now_ns();
        sink ^= bw_read2_avx512(a, b, half, it);
        t1 = now_ns();
        double gb_2r = ((double)(2 * half) * it / 1e9) / ((double)(t1 - t0) * 1e-9);

        printf("%-16s %10.2f %10.2f %10.2f %10.2f\n", tiers[ti].name, gb_r, gb_w, gb_rw, gb_2r);
        free(a);
        free(b);
    }

    // 2. LUT Gather Latency & Throughput (128 B vs 128 KiB vs vpermi2ps)
    printf("\n=== LUT Gather Latency & Throughput (38,400 pixels = 1 GBA frame, 153.6 KB) ===\n");
    {
        // Pointer chase latency: 128 B (32 u32) vs 128 KiB (32768 u32)
        size_t lens[2] = {32, 32768};
        const char *lnames[2] = {"128 B (32 u32, L1d)", "128 KiB (32K u32, L2)"};
        for (int li = 0; li < 2; li++) {
            size_t n = lens[li];
            uint32_t *next = alloc_aligned64(n * sizeof(uint32_t));
            // Sattolo single-cycle permutation
            for (size_t i = 0; i < n; i++) next[i] = (uint32_t)i;
            uint64_t rng = 0x123456789ABCDEF0ULL;
            for (size_t i = n - 1; i > 0; i--) {
                rng = rng * 6364136223846793005ULL + 1;
                size_t j = (size_t)((rng >> 32) % i);
                uint32_t t = next[i]; next[i] = next[j]; next[j] = t;
            }
            size_t steps = 20000000;
            sink ^= bench_ptr_chase(next, 100000);
            uint64_t t0 = now_ns();
            sink ^= bench_ptr_chase(next, steps);
            uint64_t t1 = now_ns();
            double ns_per = (double)(t1 - t0) / (double)steps;
            printf("  Ptr-chase latency %-24s : %5.2f ns/load\n", lnames[li], ns_per);
            free(next);
        }

        // Pixel luma LUT throughput on 38400 pixels
        const size_t npx = 38400;
        uint32_t *px = alloc_aligned64(npx * sizeof(uint32_t));
        uint64_t rng = 0xCAFEBABE12345678ULL;
        for (size_t i = 0; i < npx; i++) {
            rng = rng * 6364136223846793005ULL + 1;
            px[i] = (uint32_t)(rng >> 32);
        }
        float lr[32], lg[32], lb[32];
        for (int c = 0; c < 32; c++) {
            float e = (float)((c << 3) | (c >> 2));
            lr[c] = 0.299f * e;
            lg[c] = 0.587f * e;
            lb[c] = 0.114f * e;
        }
        float *lut15 = alloc_aligned64(32768 * sizeof(float));
        for (int b = 0; b < 32; b++)
            for (int g = 0; g < 32; g++)
                for (int r = 0; r < 32; r++)
                    lut15[(b << 10) | (g << 5) | r] = (lr[r] + lg[g]) + lb[b];

        int it = 2000;
        volatile float fsink = 0.0f;
        uint64_t t0, t1;

        fsink += bench_scalar_lut_128b(px, npx, lr, lg, lb, 50);
        t0 = now_ns(); fsink += bench_scalar_lut_128b(px, npx, lr, lg, lb, it); t1 = now_ns();
        printf("  Scalar 3x128B LUT (L1d)   : %6.2f us/frame  (%6.2f Gpx/s)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0));

        fsink += bench_scalar_lut_128k(px, npx, lut15, 50);
        t0 = now_ns(); fsink += bench_scalar_lut_128k(px, npx, lut15, it); t1 = now_ns();
        printf("  Scalar 1x128KiB LUT (L2)  : %6.2f us/frame  (%6.2f Gpx/s)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0));

        fsink += bench_avx512_gather_128k(px, npx, lut15, 50);
        t0 = now_ns(); fsink += bench_avx512_gather_128k(px, npx, lut15, it); t1 = now_ns();
        printf("  AVX-512 vpgatherdd 128KiB : %6.2f us/frame  (%6.2f Gpx/s)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0));

        fsink += bench_avx2_bitarith(px, npx, 50);
        t0 = now_ns(); fsink += bench_avx2_bitarith(px, npx, it); t1 = now_ns();
        printf("  AVX2 bit-arith luma       : %6.2f us/frame  (%6.2f Gpx/s)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0));

        fsink += bench_avx512_bitarith(px, npx, 50);
        t0 = now_ns(); fsink += bench_avx512_bitarith(px, npx, it); t1 = now_ns();
        printf("  AVX-512 bit-arith luma    : %6.2f us/frame  (%6.2f Gpx/s)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0));

        fsink += bench_avx512_vpermi2ps_128b(px, npx, lr, lg, lb, 50);
        t0 = now_ns(); fsink += bench_avx512_vpermi2ps_128b(px, npx, lr, lg, lb, it); t1 = now_ns();
        printf("  AVX-512 vpermi2ps (in-reg): %6.2f us/frame  (%6.2f Gpx/s, sink=%.1f)\n",
               (double)(t1 - t0) / (it * 1e3), ((double)npx * it) / (double)(t1 - t0), fsink * 0.0f);

        free(px);
        free(lut15);
    }

    // 3. Peak AVX2 & AVX-512 Compute
    printf("\n=== Peak Compute Throughput (Single Pinned Core) ===\n");
    {
        uint64_t iters = 50000000ULL;
        volatile double dsink = 0.0;
        uint64_t t0, t1;

        dsink += peak_fma_avx2_f32(1000000);
        t0 = now_ns(); dsink += peak_fma_avx2_f32(iters); t1 = now_ns();
        printf("  AVX2    f32x8  FMA : %7.2f GFLOP/s\n", (double)(iters * 8 * 8 * 2) / (double)(t1 - t0));

        dsink += peak_fma_avx2_f64(1000000);
        t0 = now_ns(); dsink += peak_fma_avx2_f64(iters); t1 = now_ns();
        printf("  AVX2    f64x4  FMA : %7.2f GFLOP/s\n", (double)(iters * 8 * 4 * 2) / (double)(t1 - t0));

        dsink += peak_fma_avx512_f32(1000000);
        t0 = now_ns(); dsink += peak_fma_avx512_f32(iters); t1 = now_ns();
        printf("  AVX-512 f32x16 FMA : %7.2f GFLOP/s\n", (double)(iters * 8 * 16 * 2) / (double)(t1 - t0));

        dsink += peak_fma_avx512_f64(1000000);
        t0 = now_ns(); dsink += peak_fma_avx512_f64(iters); t1 = now_ns();
        printf("  AVX-512 f64x8  FMA : %7.2f GFLOP/s\n", (double)(iters * 8 * 8 * 2) / (double)(t1 - t0));

        dsink += peak_add_avx512_f32(1000000);
        t0 = now_ns(); dsink += peak_add_avx512_f32(iters); t1 = now_ns();
        printf("  AVX-512 f32x16 ADD : %7.2f GFLOP/s (sink=%.0f)\n", (double)(iters * 8 * 16) / (double)(t1 - t0), dsink * 0.0);
    }

    (void)sink;
    return 0;
}
