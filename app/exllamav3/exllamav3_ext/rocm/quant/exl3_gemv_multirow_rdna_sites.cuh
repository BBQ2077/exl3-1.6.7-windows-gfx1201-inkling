#pragma once

// Per-bit-width launch sites of the multi-row GEMV. The entry points (exl3_gemv_multirow_rdna.cu) pick the
// width at run time and call exl3_mr_site_*<bits>; each width's kernels are instantiated in its own TU
// (exl3_gemv_multirow_rdna_k<bits>.cu, half widths in _kh.cu), so the kernels compile in parallel.
// Bodies are visible only with EXL3_MR_SITES_IMPL defined (the instantiation TUs).

#include "exl3_gemv_multirow_rdna_kern.cuh"

struct Exl3MrLaunch
{
    dim3 grid;
    dim3 block;
    size_t smem;
    cudaStream_t stream;
    bool c_fp32;
    int cb;
    int warps;
    int u;          // WMMA k-tile unroll
    int tn;         // kernel 2t N-tiles per block
    int m_tile;     // fdot2 row tile
};

#define EXL3_MR_SITE_SINGLE_ARGS Exl3GemvMrParams* pb, int size_k, int size_n, int size_m
#define EXL3_MR_SITE_MULTI_ARGS Exl3GemvMrParams* pb, const uintptr_t* B_ptr_ptr, const uintptr_t* svh_ptr_ptr, \
    half* A_had_ptr, int size_k, int size_n, int size_m, int bszm, int min_index, int max_index, \
    const int* size_n_list, void** c_list

template <int bits> void exl3_mr_site_tn_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS);
template <int bits> void exl3_mr_site_wmma_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS);
template <int bits> void exl3_mr_site_mr_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS, int core, int tpb);
template <int bits> void exl3_mr_site_tn_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS);
template <int bits> void exl3_mr_site_wmma_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS);
template <int bits> void exl3_mr_site_mr_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS, int core, int tpb,
                                               int num_tokens, int weighted);

// Run-time width -> site; widths outside the set launch nothing (as the inline switches did)
#define EXL3_MR_SWITCH_K4(site, ...) \
    switch (K) { \
        case 1: site<1>(__VA_ARGS__); break; \
        case 2: site<2>(__VA_ARGS__); break; \
        case 3: site<3>(__VA_ARGS__); break; \
        case 4: site<4>(__VA_ARGS__); break; \
    }
#define EXL3_MR_SWITCH_K8(site, ...) \
    switch (K) { \
        case 1: site<1>(__VA_ARGS__); break; \
        case 2: site<2>(__VA_ARGS__); break; \
        case 3: site<3>(__VA_ARGS__); break; \
        case 4: site<4>(__VA_ARGS__); break; \
        case 5: site<5>(__VA_ARGS__); break; \
        case 6: site<6>(__VA_ARGS__); break; \
        case 7: site<7>(__VA_ARGS__); break; \
        case 8: site<8>(__VA_ARGS__); break; \
    }
#define EXL3_MR_SWITCH_ALL(site, ...) \
    switch (K) { \
        case 1: site<1>(__VA_ARGS__); break; \
        case 2: site<2>(__VA_ARGS__); break; \
        case 3: site<3>(__VA_ARGS__); break; \
        case 4: site<4>(__VA_ARGS__); break; \
        case 5: site<5>(__VA_ARGS__); break; \
        case 6: site<6>(__VA_ARGS__); break; \
        case 7: site<7>(__VA_ARGS__); break; \
        case 8: site<8>(__VA_ARGS__); break; \
        case EXL3_HALF_BITS(1): site<EXL3_HALF_BITS(1)>(__VA_ARGS__); break; \
        case EXL3_HALF_BITS(2): site<EXL3_HALF_BITS(2)>(__VA_ARGS__); break; \
        case EXL3_HALF_BITS(3): site<EXL3_HALF_BITS(3)>(__VA_ARGS__); break; \
    }

#ifdef EXL3_MR_SITES_IMPL

#define LAUNCH_MR_M(bits_val, codebook, warps_val, m_tile, kernel_name, ...) \
    if (c_fp32) { \
        hipLaunchKernelGGL((kernel_name<bits_val, true, codebook, warps_val, m_tile>), \
            grid, block, smem, stream, __VA_ARGS__); \
    } else { \
        hipLaunchKernelGGL((kernel_name<bits_val, false, codebook, warps_val, m_tile>), \
            grid, block, smem, stream, __VA_ARGS__); \
    }
#define LAUNCH_MR_W(bits_val, codebook, warps_val, kernel_name, ...) \
    switch (m_tile) { \
        case 1: LAUNCH_MR_M(bits_val, codebook, warps_val, 1, kernel_name, __VA_ARGS__) break; \
        case 2: LAUNCH_MR_M(bits_val, codebook, warps_val, 2, kernel_name, __VA_ARGS__) break; \
        case 4: LAUNCH_MR_M(bits_val, codebook, warps_val, 4, kernel_name, __VA_ARGS__) break; \
        case 8: LAUNCH_MR_M(bits_val, codebook, warps_val, 8, kernel_name, __VA_ARGS__) break; \
    }
#define LAUNCH_MR_CB(bits_val, codebook, kernel_name, ...) \
    switch (warps) { \
        case 4:  LAUNCH_MR_W(bits_val, codebook, 4,  kernel_name, __VA_ARGS__) break; \
        case 8:  LAUNCH_MR_W(bits_val, codebook, 8,  kernel_name, __VA_ARGS__) break; \
        case 16: LAUNCH_MR_W(bits_val, codebook, 16, kernel_name, __VA_ARGS__) break; \
    }
#define LAUNCH_MR_K(bits_val, kernel_name, ...) \
    switch (cb) { \
        case 0: LAUNCH_MR_CB(bits_val, 0, kernel_name, __VA_ARGS__); break; \
        case 1: LAUNCH_MR_CB(bits_val, 1, kernel_name, __VA_ARGS__); break; \
        case 2: LAUNCH_MR_CB(bits_val, 2, kernel_name, __VA_ARGS__); break; \
    }
#define LAUNCH_MR(kernel_name, ...) \
    switch (K) { \
        case 1: LAUNCH_MR_K(1, kernel_name, __VA_ARGS__); break; \
        case 2: LAUNCH_MR_K(2, kernel_name, __VA_ARGS__); break; \
        case 3: LAUNCH_MR_K(3, kernel_name, __VA_ARGS__); break; \
        case 4: LAUNCH_MR_K(4, kernel_name, __VA_ARGS__); break; \
        case 5: LAUNCH_MR_K(5, kernel_name, __VA_ARGS__); break; \
        case 6: LAUNCH_MR_K(6, kernel_name, __VA_ARGS__); break; \
        case 7: LAUNCH_MR_K(7, kernel_name, __VA_ARGS__); break; \
        case 8: LAUNCH_MR_K(8, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(1): LAUNCH_MR_CB(EXL3_HALF_BITS(1), 2, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(2): LAUNCH_MR_CB(EXL3_HALF_BITS(2), 2, kernel_name, __VA_ARGS__); break; \
        case EXL3_HALF_BITS(3): LAUNCH_MR_CB(EXL3_HALF_BITS(3), 2, kernel_name, __VA_ARGS__); break; \
    }

// K x codebook x warps x U dispatch for the WMMA entry points (integer bitrates)
#define LAUNCH_WMMA_M(kernel, bits_val, codebook, warps_val, u_val, m_val, ...) \
    if (c_fp32) hipLaunchKernelGGL((kernel<bits_val, true, codebook, warps_val, u_val, m_val>), grid, block, smem, stream, __VA_ARGS__); \
    else hipLaunchKernelGGL((kernel<bits_val, false, codebook, warps_val, u_val, m_val>), grid, block, smem, stream, __VA_ARGS__);
#define LAUNCH_WMMA_U(kernel, bits_val, codebook, warps_val, u_val, ...) \
    if (size_m <= 8) { LAUNCH_WMMA_M(kernel, bits_val, codebook, warps_val, u_val, 8, __VA_ARGS__) } \
    else if (size_m <= 16) { LAUNCH_WMMA_M(kernel, bits_val, codebook, warps_val, u_val, 16, __VA_ARGS__) } \
    else if (size_m <= 32) { LAUNCH_WMMA_M(kernel, bits_val, codebook, warps_val, u_val, 32, __VA_ARGS__) } \
    else { LAUNCH_WMMA_M(kernel, bits_val, codebook, warps_val, u_val, 64, __VA_ARGS__) }
#define LAUNCH_WMMA_W(kernel, bits_val, codebook, warps_val, ...) \
    switch (u) { \
        case 1: LAUNCH_WMMA_U(kernel, bits_val, codebook, warps_val, 1, __VA_ARGS__) break; \
        case 2: LAUNCH_WMMA_U(kernel, bits_val, codebook, warps_val, 2, __VA_ARGS__) break; \
        default: LAUNCH_WMMA_U(kernel, bits_val, codebook, warps_val, 4, __VA_ARGS__) break; \
    }
#define LAUNCH_WMMA_CB(kernel, bits_val, codebook, ...) \
    switch (warps) { \
        case 4:  LAUNCH_WMMA_W(kernel, bits_val, codebook, 4, __VA_ARGS__) break; \
        case 8:  LAUNCH_WMMA_W(kernel, bits_val, codebook, 8, __VA_ARGS__) break; \
        case 16: LAUNCH_WMMA_W(kernel, bits_val, codebook, 16, __VA_ARGS__) break; \
    }
#define LAUNCH_WMMA_K(kernel, bits_val, ...) \
    switch (cb) { \
        case 0: LAUNCH_WMMA_CB(kernel, bits_val, 0, __VA_ARGS__) break; \
        case 1: LAUNCH_WMMA_CB(kernel, bits_val, 1, __VA_ARGS__) break; \
        case 2: LAUNCH_WMMA_CB(kernel, bits_val, 2, __VA_ARGS__) break; \
    }
#define LAUNCH_WMMA(kernel, ...) \
    switch (K) { \
        case 1: LAUNCH_WMMA_K(kernel, 1, __VA_ARGS__) break; \
        case 2: LAUNCH_WMMA_K(kernel, 2, __VA_ARGS__) break; \
        case 3: LAUNCH_WMMA_K(kernel, 3, __VA_ARGS__) break; \
        case 4: LAUNCH_WMMA_K(kernel, 4, __VA_ARGS__) break; \
        case 5: LAUNCH_WMMA_K(kernel, 5, __VA_ARGS__) break; \
        case 6: LAUNCH_WMMA_K(kernel, 6, __VA_ARGS__) break; \
        case 7: LAUNCH_WMMA_K(kernel, 7, __VA_ARGS__) break; \
        case 8: LAUNCH_WMMA_K(kernel, 8, __VA_ARGS__) break; \
    }

// TN x K x codebook x warps x M dispatch for kernel 2t (K 1-4: the bitrates this path covers)
#define LAUNCH_WMMA_TN_T(kernel, bits_val, codebook, warps_val, m_val, tn_val, ...) \
    if (c_fp32) hipLaunchKernelGGL((kernel<bits_val, true, codebook, warps_val, m_val, tn_val>), grid, block, smem, stream, __VA_ARGS__); \
    else hipLaunchKernelGGL((kernel<bits_val, false, codebook, warps_val, m_val, tn_val>), grid, block, smem, stream, __VA_ARGS__);
#define LAUNCH_WMMA_TN_M(kernel, bits_val, codebook, warps_val, m_val, ...) \
    if (tn == 2) { LAUNCH_WMMA_TN_T(kernel, bits_val, codebook, warps_val, m_val, 2, __VA_ARGS__) } \
    else { LAUNCH_WMMA_TN_T(kernel, bits_val, codebook, warps_val, m_val, 4, __VA_ARGS__) }
#define LAUNCH_WMMA_TN_W(kernel, bits_val, codebook, warps_val, ...) \
    if (size_m <= 8) { LAUNCH_WMMA_TN_M(kernel, bits_val, codebook, warps_val, 8, __VA_ARGS__) } \
    else if (size_m <= 16) { LAUNCH_WMMA_TN_M(kernel, bits_val, codebook, warps_val, 16, __VA_ARGS__) } \
    else if (size_m <= 32) { LAUNCH_WMMA_TN_M(kernel, bits_val, codebook, warps_val, 32, __VA_ARGS__) } \
    else { LAUNCH_WMMA_TN_M(kernel, bits_val, codebook, warps_val, 64, __VA_ARGS__) }
#define LAUNCH_WMMA_TN_CB(kernel, bits_val, codebook, ...) \
    switch (warps) { \
        case 4:  LAUNCH_WMMA_TN_W(kernel, bits_val, codebook, 4, __VA_ARGS__) break; \
        case 8:  LAUNCH_WMMA_TN_W(kernel, bits_val, codebook, 8, __VA_ARGS__) break; \
        case 16: LAUNCH_WMMA_TN_W(kernel, bits_val, codebook, 16, __VA_ARGS__) break; \
    }
#define LAUNCH_WMMA_TN_K(kernel, bits_val, ...) \
    switch (cb) { \
        case 0: LAUNCH_WMMA_TN_CB(kernel, bits_val, 0, __VA_ARGS__) break; \
        case 1: LAUNCH_WMMA_TN_CB(kernel, bits_val, 1, __VA_ARGS__) break; \
        case 2: LAUNCH_WMMA_TN_CB(kernel, bits_val, 2, __VA_ARGS__) break; \
    }
#define LAUNCH_WMMA_TN(kernel, ...) \
    switch (K) { \
        case 1: LAUNCH_WMMA_TN_K(kernel, 1, __VA_ARGS__) break; \
        case 2: LAUNCH_WMMA_TN_K(kernel, 2, __VA_ARGS__) break; \
        case 3: LAUNCH_WMMA_TN_K(kernel, 3, __VA_ARGS__) break; \
        case 4: LAUNCH_WMMA_TN_K(kernel, 4, __VA_ARGS__) break; \
    }

#define EXL3_MR_UNPACK \
    const dim3 grid = lp.grid; const dim3 block = lp.block; const size_t smem = lp.smem; \
    const cudaStream_t stream = lp.stream; const bool c_fp32 = lp.c_fp32; const int cb = lp.cb; \
    const int warps = lp.warps; const int u = lp.u; const int tn = lp.tn; const int m_tile = lp.m_tile; \
    (void) u; (void) tn; (void) m_tile;

template <int bits> void exl3_mr_site_tn_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS)
{
    EXL3_MR_UNPACK
    LAUNCH_WMMA_TN_K(exl3_gemv_wmma_tn_single, bits, pb, size_k, size_n, size_m)
}

template <int bits> void exl3_mr_site_wmma_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS)
{
    EXL3_MR_UNPACK
    LAUNCH_WMMA_K(exl3_gemv_wmma_dot_single, bits, pb, size_k, size_n, size_m)
}

template <int bits> void exl3_mr_site_mr_single(const Exl3MrLaunch& lp, EXL3_MR_SITE_SINGLE_ARGS, int core, int tpb)
{
    EXL3_MR_UNPACK
    if constexpr (bits > 8) { LAUNCH_MR_CB(bits, 2, exl3_gemv_mr_dot_single, pb, size_k, size_n, size_m, core, tpb); }
    else { LAUNCH_MR_K(bits, exl3_gemv_mr_dot_single, pb, size_k, size_n, size_m, core, tpb); }
}

template <int bits> void exl3_mr_site_tn_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS)
{
    EXL3_MR_UNPACK
    LAUNCH_WMMA_TN_K(exl3_gemv_wmma_tn_multi, bits, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                     size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list)
}

template <int bits> void exl3_mr_site_wmma_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS)
{
    EXL3_MR_UNPACK
    LAUNCH_WMMA_K(exl3_gemv_wmma_dot_multi, bits, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                  size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list)
}

template <int bits> void exl3_mr_site_mr_multi(const Exl3MrLaunch& lp, EXL3_MR_SITE_MULTI_ARGS, int core, int tpb,
                                               int num_tokens, int weighted)
{
    EXL3_MR_UNPACK
    if constexpr (bits > 8)
    {
        LAUNCH_MR_CB(bits, 2, exl3_gemv_mr_dot_multi, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                     size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list, core, tpb,
                     num_tokens, weighted);
    }
    else
    {
        LAUNCH_MR_K(bits, exl3_gemv_mr_dot_multi, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                    size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list, core, tpb,
                    num_tokens, weighted);
    }
}

// Explicit instantiations, one width per TU
#define EXL3_MR_INSTANTIATE_FDOT2(b) \
    template void exl3_mr_site_mr_single<b>(const Exl3MrLaunch&, EXL3_MR_SITE_SINGLE_ARGS, int, int); \
    template void exl3_mr_site_mr_multi<b>(const Exl3MrLaunch&, EXL3_MR_SITE_MULTI_ARGS, int, int, int, int);
#define EXL3_MR_INSTANTIATE_WMMA(b) \
    template void exl3_mr_site_wmma_single<b>(const Exl3MrLaunch&, EXL3_MR_SITE_SINGLE_ARGS); \
    template void exl3_mr_site_wmma_multi<b>(const Exl3MrLaunch&, EXL3_MR_SITE_MULTI_ARGS);
#define EXL3_MR_INSTANTIATE_TN(b) \
    template void exl3_mr_site_tn_single<b>(const Exl3MrLaunch&, EXL3_MR_SITE_SINGLE_ARGS); \
    template void exl3_mr_site_tn_multi<b>(const Exl3MrLaunch&, EXL3_MR_SITE_MULTI_ARGS);

#endif
