#pragma once
#include "shifter/kernels/cuda/linear/pquant/a8.h"
#include "shifter/regions/shared/cuda/gdn_input/operands.h"
namespace shifter_native::ops::detail {
void pquant_gdn_projection(const Tensor&,const Weight&,Tensor&,Tensor&,cudaStream_t,PquantA8Workspace={});
void launch_pquant_gdn_snapshot_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                   const ConstStateFieldView& conv_states,
                                   const Tensor& valid_columns,
                                   const gdn_input::HistoryDestination& destination, Tensor& query,
                                   Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream, void* prepared = nullptr, float* activation_scales = nullptr, signed char* activation_residual = nullptr);

void launch_pquant_gdn_record_fused(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 const ConstStateFieldView& conv_states,
                                 const Tensor& valid_columns, Tensor& conv_record, Tensor& query,
                                 Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream);

}
