// SPDX-License-Identifier: MIT
/* C ABI header for libgba_eval_rattle.so (verified gba-eval lockstep kernels).
 *
 * Every Rattle slice parameter (&[T] / &mut [T]) crosses the C ABI as a
 * (ptr, len) pair. Callers must guarantee non-NULL, non-aliasing mutable
 * buffers, and all minimum lengths documented above each declaration.
 */
#ifndef GBA_EVAL_RATTLE_H
#define GBA_EVAL_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Video kernels (requires all frame/scratch slice lens >= 38400) ---- */

float gba_eval_rattle_ssim_floored_base(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len,
    float *r_buf_ptr, size_t r_buf_len,
    float *c_buf_ptr, size_t c_buf_len);

float gba_eval_rattle_ssim_floored_opt(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len);

float gba_eval_rattle_luma_mae_base(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len,
    float *r_buf_ptr, size_t r_buf_len,
    float *c_buf_ptr, size_t c_buf_len);

float gba_eval_rattle_luma_mae_opt(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len);

/* Single-pass fused ssim_floored + luma_mae + diff_frame (0 ULP).
 * Writes [ssim_defect, luma_mae] into out_metrics[0..2] (requires out_metrics_len >= 2)
 * and returns 5-bit differing pixel count. */
size_t gba_eval_rattle_ssim_and_mae_fused_opt(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len,
    float *out_metrics_ptr, size_t out_metrics_len);

float gba_eval_rattle_gmsd_base(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len,
    float *ref_luma_ptr, size_t ref_luma_len,
    float *cand_luma_ptr, size_t cand_luma_len,
    float *gr_ptr, size_t gr_len,
    float *gc_ptr, size_t gc_len,
    float *gms_ptr, size_t gms_len);

float gba_eval_rattle_gmsd_opt(
    const uint32_t *ref_ptr, size_t ref_len,
    const uint32_t *cand_ptr, size_t cand_len,
    float *gms_ptr, size_t gms_len);

/* ---- Audio kernels ---- */

/* Dense [40][513] mel filterbank energies.
 * Requires: re_len >= 513, im_len >= 513, dense_len >= 20520, out_len >= 40. */
void gba_eval_rattle_mel_energies_base(
    const double *fft_re_ptr, size_t fft_re_len,
    const double *fft_im_ptr, size_t fft_im_len,
    const double *dense_ptr, size_t dense_len,
    double *out_ptr, size_t out_len);

/* Sparse mel filterbank energies with single-pass AVX2 power spectrum.
 * Requires: n_power_bins <= 513, re_len >= 513, im_len >= 513,
 *           band_*_len >= 40, out_len >= 40,
 *           for all m < 40: band_k_start[m] + band_len[m] <= n_power_bins
 *                       and band_w_off[m] + band_len[m] <= sparse_w_len. */
void gba_eval_rattle_mel_energies_opt(
    const double *fft_re_ptr, size_t fft_re_len,
    const double *fft_im_ptr, size_t fft_im_len,
    size_t n_power_bins,
    const uint32_t *band_k_start_ptr, size_t band_k_start_len,
    const uint32_t *band_w_off_ptr, size_t band_w_off_len,
    const uint32_t *band_len_ptr, size_t band_len_len,
    const double *sparse_w_ptr, size_t sparse_w_len,
    double *out_ptr, size_t out_len);

/* Stereo-left i16 -> f64 RMS + Hann windowing (1024 samples).
 * Requires: start_sample <= 100_000_000, 2 * (start_sample + 1023) < stereo_len,
 *           window_len >= 1024, left_scratch_len >= 1024 (base), out_re_len >= 1024. */
double gba_eval_rattle_stereo_left_rms_window_base(
    const int16_t *stereo_ptr, size_t stereo_len,
    const double *window_ptr, size_t window_len,
    size_t start_sample,
    double *left_scratch_ptr, size_t left_scratch_len,
    double *out_re_ptr, size_t out_re_len);

double gba_eval_rattle_stereo_left_rms_window_opt(
    const int16_t *stereo_ptr, size_t stereo_len,
    const double *window_ptr, size_t window_len,
    size_t start_sample,
    double *out_re_ptr, size_t out_re_len);

/* 40-bin CMN L1 distance. Requires: a_len >= 40, b_len >= 40. */
double gba_eval_rattle_l1_diff_base(
    const double *a_ptr, size_t a_len,
    const double *b_ptr, size_t b_len);

double gba_eval_rattle_l1_diff_opt(
    const double *a_ptr, size_t a_len,
    const double *b_ptr, size_t b_len);

#ifdef __cplusplus
}
#endif

#endif /* GBA_EVAL_RATTLE_H */
