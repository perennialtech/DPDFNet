#define _GNU_SOURCE
#include "backend.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <sched.h>
#endif
#include "full_model.h"
#ifndef DPDF_MODEL_SIZE
#error DPDF_MODEL_SIZE must identify the compiled graph.
#endif
/* With a single CPU allowed to the helper, it could not run alongside the
 * caller. On Linux the helper inherits this thread's affinity; on Windows it
 * gets the process's. A process whose threads span processor groups reports
 * no mask and has more than one CPU. */
static int one_cpu(void) {
#ifdef _WIN32
    DWORD_PTR process, system;
    return GetProcessAffinityMask(GetCurrentProcess(), &process, &system) &&
           process && !(process & (process - 1));
#else
    cpu_set_t set;
    return !sched_getaffinity(0, sizeof(set), &set) && CPU_COUNT(&set) < 2;
#endif
}
static void *create(const float *weights, size_t count, uint32_t flags) {
    if (flags & ~(uint32_t)DPDFNET_CREATE_SINGLE_THREAD) return NULL;
    void *m = NULL;
    if (!(flags & DPDFNET_CREATE_SINGLE_THREAD) && !one_cpu())
        m = dpdf_model_create(weights, count, DPDF_MODEL_LANES | DPDF_MODEL_WORKER);
    return m ? m : dpdf_model_create(weights, count, 0); /* Also if the thread failed. */
}
static int process(void *m, const float *x, const float *s, float *y, float *t) {
    return dpdf_model_process(m, x, s, y, t);
}
static size_t owned_bytes(const void *m) { return dpdf_model_owned_bytes(m); }
static void destroy(void *m) { dpdf_model_destroy(m); }
const dpdfnet_backend *BACKEND_FUNCTION(void) {
    static const dpdfnet_backend backend = {
        {DPDFNET_ABI_VERSION, MODEL_NAME, WEIGHT_HASH, 48000, 480, 962, STATE_COUNT, WEIGHT_COUNT},
        dpdf_has_avx2, create, dpdf_model_init_state, process, owned_bytes, destroy
    };
    return &backend;
}
