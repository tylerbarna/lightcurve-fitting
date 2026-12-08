// Metal compute shader port of cuda/models.cu.
//
// Two kernel families:
//   1. *_eval: forward model evaluation (draw x time -> flux)
//   2. batch_pso_cost: fused model eval + likelihood for batch PSO fitting
//      Thread grid: n_sources x n_particles. Each thread loops over its
//      source's observations.

#include <metal_stdlib>
using namespace metal;

#include "models_device.h"

// ===========================================================================
// MultiBazin: sum of K Bazin components + baseline
// ===========================================================================
//
// Params layout for K components:
//   [log_A_1, t0_1, log_tau_rise_1, log_tau_fall_1,   // component 1
//    log_A_2, t0_2, log_tau_rise_2, log_tau_fall_2,   // component 2
//    ...
//    B, log_sigma_extra]                               // shared (last 2)
// Total = 4*K + 2 params.

#define MB_COMP_PARAMS 4

inline float bazin_component_at(const thread float* p, float t) {
    float a        = exp(p[0]);
    float t0       = p[1];
    float tau_rise = exp(p[2]);
    float tau_fall = exp(p[3]);
    float dt       = t - t0;
    return a * exp(-dt / tau_fall) * lc_sigmoid(dt / tau_rise);
}

inline float multi_bazin_at(const thread float* p, int k, float t) {
    float sum = 0.0f;
    for (int c = 0; c < k; c++) {
        sum += bazin_component_at(p + c * MB_COMP_PARAMS, t);
    }
    int b_idx = k * MB_COMP_PARAMS;
    return sum + p[b_idx]; // + B
}

// ===========================================================================
// Forward evaluation kernels (one thread per draw x time)
// ===========================================================================
//
// Buffer layout (consistent across all eval kernels):
//   buffer(0): params  [n_draws * n_params]
//   buffer(1): times   [n_times]
//   buffer(2): out     [n_draws * n_times]
//   buffer(3): n_draws
//   buffer(4): n_times
//   buffer(5): n_params

// Max params across all models (Villar=7, TDE=7)
#define MAX_EVAL_PARAMS 16

kernel void bazin_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_bazin_at(local_p, times[ti]);
}

kernel void villar_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_villar_at(local_p, times[ti]);
}

kernel void tde_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_tde_at(local_p, times[ti]);
}

kernel void arnett_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_arnett_at(local_p, times[ti]);
}

kernel void magnetar_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_magnetar_at(local_p, times[ti]);
}

kernel void shock_cooling_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_shock_cooling_at(local_p, times[ti]);
}

kernel void afterglow_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= uint(n_draws * n_times)) return;
    int draw = int(gid) / n_times;
    int ti   = int(gid) % n_times;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params; j++) local_p[j] = params[draw * n_params + j];
    out[gid] = lc_afterglow_at(local_p, times[ti]);
}

// ===========================================================================
// Metzger velocity-stratified kilonova ODE (one thread per draw)
// ===========================================================================

// Metzger kernel: one thread per draw, loops over all times via shared LcKnGrid.
// params layout per draw: [log10_mej, log10_vej, log10_kappa, t0, sigma_extra]
// Output: out[draw * n_times + ti] = normalized flux at times[ti]
//
// Buffer layout:
//   buffer(0): params  [n_draws * n_params]
//   buffer(1): times   [n_times]
//   buffer(2): out     [n_draws * n_times]
//   buffer(3): n_draws
//   buffer(4): n_times
//   buffer(5): n_params

kernel void metzger_kn_eval(
    device const float* params   [[buffer(0)]],
    device const float* times    [[buffer(1)]],
    device float*       out      [[buffer(2)]],
    device const int&   n_draws  [[buffer(3)]],
    device const int&   n_times  [[buffer(4)]],
    device const int&   n_params [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int draw = int(gid);
    if (draw >= n_draws) return;

    device const float* p_dev = params + draw * n_params;
    float local_p[MAX_EVAL_PARAMS];
    for (int j = 0; j < n_params && j < MAX_EVAL_PARAMS; j++) local_p[j] = p_dev[j];
    float t0 = local_p[3];

    float phase_max = 0.005f;
    for (int i = 0; i < n_times; i++) {
        float ph = times[i] - t0;
        if (ph > phase_max) phase_max = ph;
    }

    LcKnGrid kn;
    lc_metzger_kn_grid(local_p, phase_max, &kn);
    if (!kn.ok) {
        for (int i = 0; i < n_times; i++)
            out[draw * n_times + i] = 0.0f;
        return;
    }

    for (int ti = 0; ti < n_times; ti++) {
        out[draw * n_times + ti] = lc_metzger_kn_interp(&kn, times[ti] - t0);
    }
}

// ===========================================================================
// Batch PSO cost kernel
// ===========================================================================
//
// One thread per (source, particle) pair. Each thread loops over its
// source's observations and computes the negative log-likelihood (divided
// by n_obs) -- matching PsoCost::cost on the CPU side.
//
// Buffer layout:
//   buffer(0):  all_times      [total_obs]
//   buffer(1):  all_flux       [total_obs]
//   buffer(2):  all_obs_var    [total_obs]
//   buffer(3):  all_is_upper   [total_obs]  (int 0/1)
//   buffer(4):  all_upper_flux [total_obs]
//   buffer(5):  source_offsets [n_sources + 1]
//   buffer(6):  positions      [n_sources * n_particles * n_params]
//   buffer(7):  costs          [n_sources * n_particles]
//   buffer(8):  n_sources
//   buffer(9):  n_particles
//   buffer(10): n_params
//   buffer(11): model_id

// Max params for thread-local copy (enough for all models)
#define MAX_PSO_PARAMS 16

kernel void batch_pso_cost(
    device const float* all_times      [[buffer(0)]],
    device const float* all_flux       [[buffer(1)]],
    device const float* all_obs_var    [[buffer(2)]],
    device const int*   all_is_upper   [[buffer(3)]],
    device const float* all_upper_flux [[buffer(4)]],
    device const int*   source_offsets [[buffer(5)]],
    device const float* positions      [[buffer(6)]],
    device float*       costs          [[buffer(7)]],
    device const int&   n_sources      [[buffer(8)]],
    device const int&   n_particles    [[buffer(9)]],
    device const int&   n_params       [[buffer(10)]],
    device const int&   model_id       [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= n_sources * n_particles) return;

    int src = idx / n_particles;
    int pid = idx % n_particles;

    int obs_start = source_offsets[src];
    int obs_end   = source_offsets[src + 1];
    int n_obs     = obs_end - obs_start;
    if (n_obs <= 0) { costs[idx] = 1e30f; return; }

    // Copy params to thread-local storage
    int p_offset = (src * n_particles + pid) * n_params;
    float local_p[MAX_PSO_PARAMS];
    for (int j = 0; j < n_params && j < MAX_PSO_PARAMS; j++)
        local_p[j] = positions[p_offset + j];

    int se_idx = n_params - 1; // sigma_extra is always the last parameter
    float sigma_extra = exp(local_p[se_idx]);
    float sigma_extra_sq = sigma_extra * sigma_extra;

    float neg_ll = 0.0f;

    LcKnGrid kn;
    float kn_scale = 1.0f;
    if (model_id == 7) {
        float t_max = all_times[obs_start];
        for (int i = obs_start + 1; i < obs_end; i++) t_max = max(t_max, all_times[i]);
        lc_metzger_kn_grid(local_p, t_max - local_p[3], &kn);
        float max_pred = -INFINITY;
        for (int i = obs_start; i < obs_end; i++) {
            if (!all_is_upper[i])
                max_pred = max(max_pred, lc_metzger_kn_interp(&kn, all_times[i] - local_p[3]));
        }
        kn_scale = lc_metzger_kn_scale(max_pred);
    }

    for (int i = obs_start; i < obs_end; i++) {
        float pred = (model_id == 7)
            ? kn_scale * lc_metzger_kn_interp(&kn, all_times[i] - local_p[3])
            : lc_eval_model_at(model_id, local_p, all_times[i]);
        if (!isfinite(pred)) { costs[idx] = 1e30f; return; }

        float total_var = all_obs_var[i] + sigma_extra_sq;

        if (all_is_upper[i]) {
            float z = (all_upper_flux[i] - pred) / sqrt(total_var);
            neg_ll -= lc_log_normal_cdf_d(z);
        } else {
            float diff = pred - all_flux[i];
            neg_ll += diff * diff / total_var + log(total_var);
        }
    }

    costs[idx] = neg_ll / float(n_obs);
}

// ===========================================================================
// Batch PSO cost kernel for MultiBazin
// ===========================================================================
//
// Thread grid: n_sources x n_particles.
// Each source can have a different K, passed via source_k[].
// n_params must equal 4*max_k + 2 (positions are padded).
//
// Buffer layout:
//   buffer(0):  all_times      [total_obs]
//   buffer(1):  all_flux       [total_obs]
//   buffer(2):  all_obs_var    [total_obs]
//   buffer(3):  all_is_upper   [total_obs]  (int 0/1)
//   buffer(4):  all_upper_flux [total_obs]
//   buffer(5):  source_offsets [n_sources + 1]
//   buffer(6):  positions      [n_sources * n_particles * n_params]
//   buffer(7):  costs          [n_sources * n_particles]
//   buffer(8):  source_k       [n_sources]
//   buffer(9):  n_sources
//   buffer(10): n_particles
//   buffer(11): n_params

// Max params for MultiBazin: 4*max_k + 2; support up to k=5 => 22
#define MAX_MB_PARAMS 24

kernel void batch_pso_cost_multi_bazin(
    device const float* all_times      [[buffer(0)]],
    device const float* all_flux       [[buffer(1)]],
    device const float* all_obs_var    [[buffer(2)]],
    device const int*   all_is_upper   [[buffer(3)]],
    device const float* all_upper_flux [[buffer(4)]],
    device const int*   source_offsets [[buffer(5)]],
    device const float* positions      [[buffer(6)]],
    device float*       costs          [[buffer(7)]],
    device const int*   source_k       [[buffer(8)]],
    device const int&   n_sources      [[buffer(9)]],
    device const int&   n_particles    [[buffer(10)]],
    device const int&   n_params       [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= n_sources * n_particles) return;

    int src = idx / n_particles;
    int pid = idx % n_particles;

    int obs_start = source_offsets[src];
    int obs_end   = source_offsets[src + 1];
    int n_obs     = obs_end - obs_start;
    if (n_obs <= 0) { costs[idx] = 1e30f; return; }

    int k = source_k[src];

    // Copy params to thread-local storage
    int p_offset = (src * n_particles + pid) * n_params;
    float local_p[MAX_MB_PARAMS];
    for (int j = 0; j < n_params && j < MAX_MB_PARAMS; j++)
        local_p[j] = positions[p_offset + j];

    int se_idx = k * MB_COMP_PARAMS + 1; // sigma_extra is after B
    float sigma_extra = exp(local_p[se_idx]);
    float sigma_extra_sq = sigma_extra * sigma_extra;

    float neg_ll = 0.0f;
    for (int i = obs_start; i < obs_end; i++) {
        float pred = multi_bazin_at(local_p, k, all_times[i]);
        if (!isfinite(pred)) { costs[idx] = 1e30f; return; }

        float total_var = all_obs_var[i] + sigma_extra_sq;

        if (all_is_upper[i]) {
            float z = (all_upper_flux[i] - pred) / sqrt(total_var);
            neg_ll -= lc_log_normal_cdf_d(z);
        } else {
            float diff = pred - all_flux[i];
            neg_ll += diff * diff / total_var + log(total_var);
        }
    }

    costs[idx] = neg_ll / float(n_obs);
}
