// SPDX-License-Identifier: Apache-2.0
#include "shifter_quant/cuda.h"
extern "C" {
shq_status shq_cuda_fit(shq_codec, size_t, size_t, const float *, size_t, const uint16_t *, size_t,
                        unsigned, int, int8_t *, size_t, int8_t *, size_t, uint16_t *, size_t,
                        uint16_t *, size_t) {
    return SHQ_UNSUPPORTED;
}
int shq_cuda_available(void) { return 0; }
shq_status shq_cuda_query(shq_codec, size_t, size_t, int, shq_cuda_support *result) {
    if (!result || result->struct_size != sizeof(*result))
        return SHQ_INVALID_ARGUMENT;
    *result = {};
    result->struct_size = sizeof(*result);
    result->device_major = -1;
    result->device_minor = -1;
    result->reason = "CUDA backend not built";
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_create(const shq_matrix_view *, const shq_cuda_options *, shq_cuda_plan **) {
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_create_phased(const shq_matrix_view *, const shq_cuda_options *, shq_cuda_plan **) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_workspace_size_for(const shq_cuda_plan *, shq_activation, size_t, size_t *) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_execution_for(const shq_cuda_plan *, shq_activation, size_t, const char **) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_run_for(shq_cuda_plan *, shq_activation, const void *, shq_dtype, size_t, float *, void *, size_t, void *) { return SHQ_UNSUPPORTED; }
void shq_cuda_destroy(shq_cuda_plan *) {}
shq_status shq_cuda_get_info(const shq_cuda_plan *, shq_cuda_info *) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_execution(const shq_cuda_plan *, size_t, const char **) {
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_workspace_size(const shq_cuda_plan *, size_t, size_t *) {
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_run(shq_cuda_plan *, const void *, shq_dtype, size_t, float *, void *, size_t,
                        void *) {
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_run_host(shq_cuda_plan *, const float *, size_t, float *) {
    return SHQ_UNSUPPORTED;
}
shq_status shq_cuda_allocate(size_t, void **) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_allocate_on_device(size_t, int, void **) { return SHQ_UNSUPPORTED; }
void shq_cuda_free(void *) {}
shq_status shq_cuda_copy_to_device(void *, const void *, size_t) { return SHQ_UNSUPPORTED; }
shq_status shq_cuda_copy_to_host(void *, const void *, size_t) { return SHQ_UNSUPPORTED; }
}
