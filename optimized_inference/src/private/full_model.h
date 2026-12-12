#ifndef DPDF_FULL_MODEL_H
#define DPDF_FULL_MODEL_H
#include "dpdf_dprnn.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Fixed W7A8 spectral model with FP32 state and selected FP32 operators.
 * Caller verifies the exported weight SHA-256 before calling create.
 * Spectrum: 962 interleaved real/imag float32 values per 480-sample hop.
 * Caller owns stream state and may update input/state in place.
 * No allocation during process.
 */
typedef struct dpdf_model dpdf_model;
#if DPDF_MODEL_SIZE == 2
#define BACKEND_FUNCTION dpdfnet_backend2
#define MODEL_NAME "dpdfnet2_48khz_hr"
#define WEIGHT_HASH "cb7248b8fccbff7b32f254ec2ed0061e604514b2ccd98d997cd081a876424e7b"
#define WEIGHT_COUNT 2582444
#define STATE_COUNT 56436
#elif DPDF_MODEL_SIZE == 8
#define BACKEND_FUNCTION dpdfnet_backend8
#define MODEL_NAME "dpdfnet8_48khz_hr"
#define WEIGHT_HASH "5a5bb67a8619090c54dc2793536fe813fe38123b236d445f3433aafe3075529d"
#define WEIGHT_COUNT 3633068
#define STATE_COUNT 90228
#else
#error Unsupported model size.
#endif
/* Initialize/reset exactly STATE_COUNT floats. */
int dpdf_model_init_state(float *state);
/* Creation flags. LANES gives the DF branch private scratch in
 * a two-lane schedule; WORKER (which requires LANES) gives that lane its own
 * thread. LANES alone runs both lanes on the calling thread. */
#define DPDF_MODEL_LANES 1u
#define DPDF_MODEL_WORKER 2u
dpdf_model *dpdf_model_create(const float *weights, size_t count, unsigned flags);
size_t dpdf_model_owned_bytes(const dpdf_model *);
void dpdf_model_destroy(dpdf_model *model);
int dpdf_model_process(dpdf_model *model, const float *spec, const float *state_in,
                                 float *spec_out, float *state_out);
/* Test support: poison scratch with distinct NaNs to catch reads before writes. */
void dpdf_model_scramble(dpdf_model *model, uint32_t seed);
/* Test support: a worker context runs its next hops sequentially. */
void dpdf_model_pause(dpdf_model *model, int hops);
#ifdef __cplusplus
}
#endif
#endif
