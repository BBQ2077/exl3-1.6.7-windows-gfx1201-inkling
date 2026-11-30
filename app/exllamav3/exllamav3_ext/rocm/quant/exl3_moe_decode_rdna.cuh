#pragma once

// exl3_rocm_moe_decode with the activation selectable (exl3_gemv_multirow_rdna.cu):
// act 0 = SiLU (act_limit clamp, act_mul_kernel_h semantics), act 1 = Inkling2 softcapped SwiGLU
// softcap(g, act_limit) * sigmoid(g) * softcap(u, act_limit2), the coop kernel's act_softcap_swiglu
#include <ATen/ATen.h>
void exl3_rocm_moe_decode_act
(
    const at::Tensor& y,
    const at::Tensor& sel,
    const at::Tensor& weights,
    const at::Tensor& gu_trellis,
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    at::Tensor& yh,
    at::Tensor& gu,
    at::Tensor& a_had,
    at::Tensor& out,
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    double act_limit,
    int64_t act,
    double act_limit2
);
