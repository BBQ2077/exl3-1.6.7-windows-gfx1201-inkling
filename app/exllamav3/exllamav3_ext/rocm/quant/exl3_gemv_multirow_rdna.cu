// =============================================================================
// Multi-row GEMV for RDNA, fdot2 m = 2..8, gfx12 WMMA m = 2..32
// =============================================================================
//
// The GEMV fast paths take m == 1 only; at m = 2..8 -- speculative-decoding
// verify steps (MTP, DFlash, n-gram drafts) -- every dense linear used to fall
// to the cooperative tile GEMM, which pads the rows to a 16-row tile and walks
// the weights at a fraction of the GEMV's bandwidth, making the dense linears
// the largest kernel class of a verify step.
//
// This path reads the weights once for up to 8 rows. The dot core is the
// barrier-free m == 1 core (exl3_gemv_dot_tile_direct) with a row tile M in
// {2, 4, 8} chosen as the smallest >= m: one B dequant per k-tile feeds M
// pairs of fdot2 accumulators, and each row's chain is exactly the m == 1
// chain, so row r of an m-row call is bit-identical to a separate m == 1 call
// on that row. Rows past m are
// computed on row m - 1's data and never stored.
//
// Structure is the pre-fusion three-kernel form, deliberately. The fused
// m == 1 kernels rotate the input into LDS in their prologue, which does not
// extend to m rows on a 64 KB-per-workgroup part (8 x 12288 halves is 196 KB,
// and the rotation is redundant across a matrix's N-tile blocks). So:
//
//   1. exl3_gemv_mr_had_in_{single,multi}   rotates the m rows of every slab
//      into A_had (global; L2-resident thereafter) and hosts the graph patch
//      sites, republishing the patchable pointers the dot kernel needs through
//      a per-device Exl3GemvMrParams block (the pattern of exl3_mgemv_rdna.cu)
//   2. exl3_gemv_mr_dot_{single,multi}      split-K GEMV, one block per
//      (slot, N-tile), M rows per warp; the fused output epilogue (last-
//      arriving warp per 128-wide segment, exl3_gemv_kernel_rdna.cuh)
//      rotates the m row segments in place
//
// Two launches per call at m > 1 is irrelevant: the verify step is GPU-bound.
// A part with more LDS could rotate the rows in-kernel (the
// helpers are shared), gated on a runtime LDS budget; not done here.
//
// Routing: exl3_gemm_gr and exl3_mgemm_gr call the two try_launch entry
// points for 2 <= m <= EXL3_GEMV_MAX_M (default 32; 1 switches the path off;
// m > 8 only on the gfx12 WMMA kernel)
// before the cooperative kernels, in and out of graph capture. The
// multi-matrix form declines sliced mode.
//
// Routing weights (the MoE down projection's weighted reduce):
// at m == 1 the multi-matrix form takes weighted calls too, with the
// exl3_mgemv fused epilogue verbatim (exl3_gemv_fused_epilogue: rotate the
// segment with scale * weights[orig_pos], then the last rotated slot runs the
// grouped num_tokens reduction in exl3_mgemv_reduce_kernel's order), so the
// output is bit-identical to the LDS-prologue exl3_mgemv_dot_kernel_splitk it
// replaces there -- the dot core, wave count and N-tiles per block are the
// same rule on the same shape; only where the rotated input lives differs
// (A_had in L2 instead of per-block LDS).
// EXL3_ROCM_MR_WEIGHTED=0 restores the decline (weighted calls go back to
// exl3_mgemv_try_launch). num_tokens > 1 is accepted without range packing
// (min_index < 0), the case the grouped reduction divides evenly.
//
// Source layout: kernel templates in exl3_gemv_multirow_rdna_kern.cuh; the per-width launch sites
// (exl3_gemv_multirow_rdna_sites.cuh) are instantiated in exl3_gemv_multirow_rdna_k1..k8.cu and _kh.cu
// (half widths), one TU per width, so they compile in parallel; this TU keeps the run-time state
// (env switches, per-device parameter blocks, WMMA eligibility), the rotation kernels hosting the
// graph sites, the entry points and the MoE decode op.
// =============================================================================

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../../util.h"
#include "../../util.cuh"
#include "../../graph.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_kernel_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"
#include "exl3_gemv_multirow_rdna_kern.cuh"
#include "exl3_gemv_multirow_rdna_sites.cuh"
#include "exl3_moe_decode_rdna.cuh"

#include <cstdlib>
#include <mutex>
#include <atomic>
#include <cstring>

int exl3_gemv_max_m()
{
    const char* env = std::getenv("EXL3_GEMV_MAX_M");
    if (!env) return 32;
    int v = atoi(env);
    return v < 1 ? 1 : (v > 64 ? 64 : v);
}

// m == 1 goes through this structure too, with a row tile of 1 -- rows read
// from L2, no rotated row in LDS -- ahead of the fused m == 1 kernels
// (EXL3_GEMV_MR_M1=0 restores those): the fused kernels' LDS prologue costs
// occupancy, which outweighs the saved launch. Logits are bit-identical
// either way. The fused kernels keep the weighted-reduce MoE down projection
// (this path declines weights) and lm_head-scale widths (the m == 1 single-warp form; leaving them there
// keeps the two routes bit-identical where both split K).
static bool exl3_gemv_mr_m1_enabled()
{
    const char* env = std::getenv("EXL3_GEMV_MR_M1");
    if (!env) return true;
    return atoi(env) != 0;
}

static bool exl3_gemv_mr_weighted_enabled()
{
    static const bool on = []
    {
        const char* env = std::getenv("EXL3_ROCM_MR_WEIGHTED");
        return !env || atoi(env) != 0;
    }();
    return on;
}

static inline int exl3_gemv_mr_min_m(int n_tiles)
{
    return (exl3_gemv_mr_m1_enabled() && n_tiles <= EXL3_GEMV_SPLITK_MAX_TILES) ? 1 : 2;
}

// Half-integer bitrates (EXL3_HALF_BITS(K), K = 1..3, mul1): the tiles core's
// dq8_half decoder (exl3_gemv_tiles_rdna.cuh) on the same bodies. Callers
// pass the pseudo width only for half-rate weights and only while this is on;
// re-read per call (half-rate calls only -- integer calls never reach it).
bool exl3_rocm_half_gemv_enabled()
{
    const char* env = std::getenv("EXL3_ROCM_HALF_GEMV");
    return !env || atoi(env) != 0;
}

// Widths this file dispatches: integer 1..8 (any codebook), half 1.5 / 2.5 / 3.5 (mul1)
static inline bool exl3_gemv_mr_k_ok(int K, int cb)
{
    if (K >= 1 && K <= 8) return true;
    return K >= EXL3_HALF_BITS(1) && K <= EXL3_HALF_BITS(3) && cb == 2;
}


static Exl3GemvMrParams* exl3_gemv_mr_param_block(int device, bool allow_alloc)
{
    static std::mutex mtx;
    static Exl3GemvMrParams* blocks[64] = {};
    if (device < 0 || device >= 64) return nullptr;
    std::lock_guard<std::mutex> lock(mtx);
    if (!blocks[device] && allow_alloc)
    {
        void* p = nullptr;
        if (cudaMalloc(&p, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            return nullptr;
        }
        if (cudaMemset(p, 0, sizeof(Exl3GemvMrParams)) != cudaSuccess)
        {
            (void) cudaGetLastError();
            cudaFree(p);
            return nullptr;
        }
        blocks[device] = (Exl3GemvMrParams*) p;
    }
    return blocks[device];
}

void exl3_gemv_multirow_prewarm(int device)
{
    (void) exl3_gemv_mr_param_block(device, true);
}

// =============================================================================
// Kernel 1: input rotation, m rows per slab, and the graph patch sites
// =============================================================================
// One warp per (slab, row, 128-block). The single-matrix form hosts the six
// GP_gemm_* sites (argument order 0-5 load-bearing; B, C, svh are patch hosts
// only) and the multi-matrix form the four GP_mgemm_* sites (0-3; weights is a
// patch host only -- the path declines weighted calls).

static __global__
__launch_bounds__(256)
void exl3_gemv_mr_had_in_single
(
    const half* __restrict__ A,        // 0: GP_gemm_A
    const uint16_t* __restrict__ B,    // 1: GP_gemm_B_trellis (patch host only)
    void* __restrict__ C,              // 2: GP_gemm_C (patch host only)
    const half* __restrict__ suh,      // 3: GP_gemm_B_suh
    half* __restrict__ A_had,          // 4: GP_gemm_A_had
    const half* __restrict__ svh,      // 5: GP_gemm_B_svh (patch host only)
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_m
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->B = B;
        pb->C = C;
        pb->A_had = A_had;
        pb->svh = svh;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= size_m * k_segs) return;
    const int row = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int64_t off = (int64_t) row * size_k + seg * 128;
    exl3_gemv_had_in_128(A + off, A_had + off, suh + seg * 128, lane);
}

static __global__
__launch_bounds__(256)
void exl3_gemv_mr_had_in_multi
(
    const half* __restrict__ A,          // 0: GP_mgemm_A
    void* __restrict__ C,                // 1: GP_mgemm_C (patch host only)
    const int64_t* __restrict__ indices, // 2: GP_mgemm_indices
    const half* __restrict__ weights,    // 3: GP_mgemm_weights (patch host only)
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ suh_list,
    half* __restrict__ A_had,
    const int size_k,
    const int size_m,
    const int bszm_in,
    const int bszm,
    const int min_index,
    const int max_index
)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        pb->Cm = C;
        pb->indices = indices;
        pb->weights = weights;
    }
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= bszm * size_m * k_segs) return;
    const int j   = warp_id / (size_m * k_segs);
    const int row = (warp_id / k_segs) % size_m;
    const int seg = warp_id % k_segs;

    int orig_pos;
    int mat_index = exl3_mgemv_mat_index(indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;

    const half* suh = (const half*) suh_list[mat_index];
    // A slab j (or the broadcast input), row `row`; A_had slabs follow packed slot numbering
    const half* A_src = (bszm_in == 1 ? A : A + (int64_t) j * size_m * size_k)
                        + (int64_t) row * size_k + seg * 128;
    half* dst = A_had + ((int64_t) j * size_m + row) * size_k + seg * 128;
    exl3_gemv_had_in_128(A_src, dst, suh + seg * 128, lane);
}

// EXL3_GEMV_WMMA=1 opts in, but only gfx1200/gfx1201 have the kernel body (other device variants
// trap), so eligibility is checked per device once and cached; elsewhere the fdot2 path runs
static inline bool exl3_gemv_wmma_enabled(int device)
{
    const char* env = std::getenv("EXL3_GEMV_WMMA");   // read per call: tests toggle it at runtime
    static std::atomic<int8_t> eligible[64] = {};       // 0 unknown, 1 yes, -1 no
    if (!env || atoi(env) == 0 || device < 0 || device >= 64) return false;
    int8_t e = eligible[device].load(std::memory_order_relaxed);
    if (!e)
    {
        hipDeviceProp_t props{};
        bool ok = hipGetDeviceProperties(&props, device) == hipSuccess && props.warpSize == 32 &&
                  (std::strncmp(props.gcnArchName, "gfx1200", 7) == 0 ||
                   std::strncmp(props.gcnArchName, "gfx1201", 7) == 0) &&
                  (props.gcnArchName[7] == '\0' || props.gcnArchName[7] == ':');
        e = ok ? 1 : -1;
        eligible[device].store(e, std::memory_order_relaxed);
    }
    return e > 0;
}

// k-tiles decoded per WMMA batch: 1, 2 or 4 (default)
static inline int exl3_gemv_wmma_unroll()
{
    const char* env = std::getenv("EXL3_GEMV_WMMA_U");
    int v = env ? atoi(env) : 4;
    return v >= 4 ? 4 : (v >= 2 ? 2 : 1);
}

// =============================================================================
// Host dispatch
// =============================================================================

// fdot2 row tile; m > 8 never reaches the fdot2 kernels (the entry points route it to WMMA or decline)
static inline int exl3_gemv_mr_row_tile(int size_m)
{
    return size_m <= 1 ? 1 : (size_m <= 2 ? 2 : (size_m <= 4 ? 4 : 8));
}

// Split-K wave count: the m == 1 rule (shape-aware; EXL3_GEMV_SPLITK_WARPS
// overrides), which keeps row r of an m-row call bit-identical to the m == 1
// split-K result for the same shape. Above the m == 1 single-warp threshold
// (lm_head-scale outputs) the m == 1 path uses one warp per tile; here the
// block count alone saturates the device, so the narrowest split is used.
static inline int exl3_gemv_mr_warps(int size_k, int n_tiles, int bszm)
{
    if (n_tiles > EXL3_GEMV_SPLITK_MAX_TILES) return 4;
    return exl3_gemv_splitk_warps(size_k / 16, n_tiles, bszm);
}

bool exl3_gemv_multirow_try_launch
(
    const half* A_ptr,
    const uint16_t* B_ptr,
    void* C_ptr,
    const half* suh_ptr,
    half* A_had_ptr,
    const half* svh_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    int cb,
    bool c_fp32,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_m > 8 && (!exl3_gemv_wmma_enabled(device) || K < 1 || K > 8)) return false;
    if (size_k % 128 || size_n % 128) return false;
    if (!suh_ptr || !A_had_ptr || !svh_ptr) return false;
    if (size_n / 128 > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Rotation + patch sites
    {
        int blocks = CEIL_DIVIDE(size_m * (size_k / 128) * 32, 256);
        hipLaunchKernelGGL
        (
            exl3_gemv_mr_had_in_single,
            dim3(blocks), dim3(256), 0, stream,
            A_ptr, B_ptr, C_ptr, suh_ptr, A_had_ptr, svh_ptr, pb, size_k, size_m
        );
        if (graph)
        {
            void* k = (void*) exl3_gemv_mr_had_in_single;
            graph->record_param(k, GP_gemm_A, 0);
            graph->record_param(k, GP_gemm_B_trellis, 1);
            graph->record_param(k, GP_gemm_C, 2);
            graph->record_param(k, GP_gemm_B_suh, 3);
            graph->record_param(k, GP_gemm_A_had, 4);
            graph->record_param(k, GP_gemm_B_svh, 5);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2w. gfx12 WMMA GEMV (see exl3_gemv_wmma_dot_single), integer bitrates
    if (exl3_gemv_wmma_enabled(device) && K >= 1 && K <= 8 && size_m >= 2)
    {
        const int n_tiles = size_n / 16;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1);
        // M = 64 doubles the reduction scratch (WARPS x 64 x 16 floats); cap the wave count so the
        // B staging slots plus sh_red stay under the 64 KB workgroup limit
        if (size_m > 32 && warps > 8) warps = 8;
        const int tn = K <= 4 ? exl3_gemv_wmma_tn() : 1;
        if (tn > 1)
        {
            dim3 grid(n_tiles / tn, 1);
            dim3 block(warps * 32);
            size_t smem = exl3_gemv_wmma_tn_smem_bytes(warps, tn, size_m);
            const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, 0, tn, 0 };
            EXL3_MR_SWITCH_K4(exl3_mr_site_tn_single, lp, pb, size_k, size_n, size_m)
            return true;
        }
        dim3 grid(n_tiles, 1);
        dim3 block(warps * 32);
        const int u = size_m > 32 ? 2 : exl3_gemv_wmma_unroll();   // M = 64: keep the accumulator tile small
        size_t smem = exl3_gemv_wmma_smem_bytes(warps, u, size_m);
        const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, u, 1, 0 };
        EXL3_MR_SWITCH_K8(exl3_mr_site_wmma_single, lp, pb, size_k, size_n, size_m)
        return true;
    }

    // 2. GEMV, M rows per warp, fused output epilogue
    {
        const int n_tiles = size_n / 16;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, 1);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const int core = exl3_gemv_core_mode();
        const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, 1, warps);
        dim3 grid(n_tiles / tpb, 1);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);
        const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, 0, 1, m_tile };
        EXL3_MR_SWITCH_ALL(exl3_mr_site_mr_single, lp, pb, size_k, size_n, size_m, core, tpb)
    }
    return true;
}

bool exl3_mgemv_multirow_try_launch
(
    const half* A_ptr,
    const uintptr_t* B_ptr_ptr,
    void* C_ptr,
    const uintptr_t* suh_ptr_ptr,
    half* A_had_ptr,
    const uintptr_t* svh_ptr_ptr,
    const int64_t* indices_ptr,
    const half* weights_ptr,
    int size_m,
    int size_k,
    int size_n,
    int K,
    int cb,
    bool c_fp32,
    int bszm_in,
    int bszm_out,
    int min_index,
    int max_index,
    int num_tokens,
    const int* size_n_list,
    void** c_list,
    int device,
    cudaStream_t stream,
    Graph* graph
)
{
    if (size_m < exl3_gemv_mr_min_m(size_n / 16) || size_m > exl3_gemv_max_m()) return false;
    if (!exl3_gemv_mr_k_ok(K, cb)) return false;
    if (size_m > 8 && (!exl3_gemv_wmma_enabled(device) || K < 1 || K > 8)) return false;
    if (size_k % 128 || size_n % 128) return false;
    // Weighted calls (MoE down) at m == 1 with the mgemv epilogue; see the header
    const bool weighted = weights_ptr != nullptr;
    if (size_m > 8 && (weighted || num_tokens != 1)) return false;
    if (weighted && (size_m != 1 || !exl3_gemv_mr_weighted_enabled())) return false;
    if (weighted)
    {
        // The weighted form stands in for exl3_mgemv_try_launch, so it honors that
        // path's kill switch (EXL3_MGEMV=0 pins the cooperative kernel)
        const char* mg = std::getenv("EXL3_MGEMV");
        if (mg && atoi(mg) == 0) return false;
    }
    if (num_tokens < 1 || (num_tokens != 1 && min_index >= 0)) return false;
    if (weighted && size_n_list) return false;
    if (weighted && (!exl3_gemv_fuse_out_enabled() || size_n / 128 > EXL3_MGEMV_RED_COUNTERS)) return false;
    if ((size_n_list != nullptr) != (c_list != nullptr)) return false;
    if (size_n_list && min_index >= 0) return false;
    if (!suh_ptr_ptr || !A_had_ptr || !svh_ptr_ptr) return false;
    int bszm = MAX(bszm_in, bszm_out);
    if (bszm < 1 || bszm > 128) return false;
    if (bszm * (size_n / 128) > EXL3_MGEMV_SEG_COUNTERS) return false;
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, graph == nullptr);
    if (!pb) return false;

    // 1. Rotation + patch sites
    {
        int blocks = CEIL_DIVIDE(bszm * size_m * (size_k / 128) * 32, 256);
        hipLaunchKernelGGL
        (
            exl3_gemv_mr_had_in_multi,
            dim3(blocks), dim3(256), 0, stream,
            A_ptr, C_ptr, indices_ptr, weights_ptr, pb, suh_ptr_ptr, A_had_ptr,
            size_k, size_m, bszm_in, bszm, min_index, max_index
        );
        if (graph)
        {
            void* k = (void*) exl3_gemv_mr_had_in_multi;
            graph->record_param(k, GP_mgemm_A, 0);
            graph->record_param(k, GP_mgemm_C, 1);
            graph->record_param(k, GP_mgemm_indices, 2);
            graph->record_param(k, GP_mgemm_weights, 3);
            graph->record_param(k, GP_end, 0);
        }
    }

    // 2w. gfx12 WMMA GEMV, unweighted single-token calls at integer bitrates
    if (exl3_gemv_wmma_enabled(device) && !weighted && num_tokens == 1 && K >= 1 && K <= 8 && size_m >= 2)
    {
        const int n_tiles = size_n / 16;
        int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm);
        if (size_m > 32 && warps > 8) warps = 8;
        const int tn = K <= 4 ? exl3_gemv_wmma_tn() : 1;
        if (tn > 1)
        {
            dim3 grid(n_tiles / tn, bszm);
            dim3 block(warps * 32);
            size_t smem = exl3_gemv_wmma_tn_smem_bytes(warps, tn, size_m);
            const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, 0, tn, 0 };
            EXL3_MR_SWITCH_K4(exl3_mr_site_tn_multi, lp, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                              size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list)
            return true;
        }
        const int u = size_m > 32 ? 2 : exl3_gemv_wmma_unroll();
        dim3 grid(n_tiles, bszm);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_wmma_smem_bytes(warps, u, size_m);
        const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, u, 1, 0 };
        EXL3_MR_SWITCH_K8(exl3_mr_site_wmma_multi, lp, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                          size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list)
        return true;
    }

    // 2. GEMV
    {
        const int n_tiles = size_n / 16;
        // Multi-token calls (num_tokens groups of slots, the batched MoE route) size
        // the split-K from one token's slot count, so every slot keeps the reduction
        // order of a single-token call on the same experts (bit-identical rows)
        const int bszm_rule = (num_tokens > 1 && bszm % num_tokens == 0) ? bszm / num_tokens : bszm;
        const int warps = exl3_gemv_mr_warps(size_k, n_tiles, bszm_rule);
        const int m_tile = exl3_gemv_mr_row_tile(size_m);
        const int core = exl3_gemv_core_mode();
        const int tpb = exl3_gemv_tiles_tpb(core, device, n_tiles, bszm, warps);
        dim3 grid(n_tiles / tpb, bszm);
        dim3 block(warps * 32);
        size_t smem = exl3_gemv_mr_smem_bytes(warps, m_tile);
        const Exl3MrLaunch lp { grid, block, smem, stream, c_fp32, cb, warps, 0, 1, m_tile };
        EXL3_MR_SWITCH_ALL(exl3_mr_site_mr_multi, lp, pb, B_ptr_ptr, svh_ptr_ptr, A_had_ptr,
                           size_k, size_n, size_m, bszm, min_index, max_index, size_n_list, c_list, core, tpb,
                           num_tokens, weighted ? 1 : 0)
    }
    return true;
}

#undef EXL3_MR_SWITCH_ALL
#undef EXL3_MR_SWITCH_K8
#undef EXL3_MR_SWITCH_K4

// =============================================================================
// Routed-MoE decode in four launches: exl3_rocm::moe_decode
// =============================================================================
//
// The per-token MoE route runs a routed expert block as exl3_mgemm(gate) +
// exl3_mgemm(up) + silu_mul + exl3_mgemm(down, weighted): seven dependent
// launches per layer at m == 1 (each mgemm is a rotation + a dot kernel here),
// and every one of them costs a command-processor gap on top of its run time --
// decode is GPU-bound (the host runs ahead), so launches are paid in GPU time.
// This op runs the same arithmetic in four:
//
//   1. exl3_moe_dec_had_gu    rotate each token's input once per (slot, gate|up)
//                             into yh -- slot j < S is gate[sel[j]], j >= S is
//                             up[sel[j - S]]; token = (j mod S) / top_k, read in
//                             place (no replicated input rows at bsz > 1)
//   2. exl3_moe_dec_dot       gate and up as one 2S-slot split-K GEMV (the
//                             multi-row body, row tile 1, fused output rotation)
//   3. exl3_moe_dec_had_act   silu(gate) * up in registers (act_mul_kernel_h's
//                             half2 arithmetic and act_limit clamp, verbatim),
//                             rotated with the down projection's suh into A_had
//   4. exl3_moe_dec_dot       down, weighted, with the mgemv fused epilogue's
//                             grouped reduce: token t's routed sum -> out row t
//
// Every value is the one the four-mgemm route produces: the rotations, dot core
// and epilogues are the same functions; the split-K wave count is sized from one
// token's slot count per matrix (top_k), exactly the rule the separate calls
// apply; the activation is elementwise in the same half2 ops. Pointer tables:
// gate and up concatenated (2E entries, built once at load). SILU with a gated
// MLP only; the caller falls back to the mgemm route otherwise.

__device__ __forceinline__ half2 exl3_moe_silu_h2(half2 x)   // activation_kernels.cuh _silu(half2)
{
    half2 one = __float2half2_rn(1.0f);
    half2 neg_x = __hneg2(x);
    half2 e = h2exp(neg_x);
    half2 sum = __hadd2(one, e);
    half2 r = h2rcp(sum);
    half2 result = __hmul2(x, r);
    return result;
}

// exl3_gemv_had_in_128 with the 128 input halves already in registers (v)
__device__ __forceinline__ void exl3_moe_had_in_128_v
(
    half4 v,
    half* output_ptr,
    const half* __restrict__ scale,
    const int lane
)
{
    half4 scales = ((const half4*) scale)[lane];
    v.x = __hmul2(v.x, scales.x);
    v.y = __hmul2(v.y, scales.y);

    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    const float r_scale = 0.088388347648f;  // 1/sqrt(128)
    v.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    v.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);

    ((half4*) output_ptr)[lane] = v;
}

static __global__
__launch_bounds__(256)
void exl3_moe_dec_had_gu
(
    const half* __restrict__ y,            // (bsz, size_k)
    const int64_t* __restrict__ sel,       // (S)
    const uintptr_t* __restrict__ suh_gu,  // (2E)
    half* __restrict__ yh,                 // (2S, size_k)
    const int size_k,
    const int S,
    const int top_k,
    const int E
)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= 2 * S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int js = j < S ? j : j - S;
    const int mat = (int) sel[js] + (j < S ? 0 : E);
    const int token = js / top_k;
    const half* suh = (const half*) suh_gu[mat];
    exl3_gemv_had_in_128(y + (int64_t) token * size_k + seg * 128,
                         yh + (int64_t) j * size_k + seg * 128, suh + seg * 128, lane);
}

static __global__
__launch_bounds__(256)
void exl3_moe_dec_had_act
(
    const half* __restrict__ gu,           // (2S, size_k): gate rows, then up rows
    const int64_t* __restrict__ sel,       // (S)
    const uintptr_t* __restrict__ suh_d,   // (E)
    half* __restrict__ a_had,              // (S, size_k)
    const int size_k,
    const int S,
    const float act_limit,
    const int act,
    const float act_limit2
)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    const int k_segs = size_k / 128;
    if (warp_id >= S * k_segs) return;
    const int j = warp_id / k_segs;
    const int seg = warp_id % k_segs;
    const int64_t off = (int64_t) j * size_k + seg * 128;
    half4 g = ((const half4*) (gu + off))[lane];
    half4 u = ((const half4*) (gu + (int64_t) S * size_k + off))[lane];

    if (act == 1)
    {
        // act_softcap_swiglu (exl3_moe_coop_kernel.cuh), fp32 per element
        float2 gf[2] = { __half22float2(g.x), __half22float2(g.y) };
        float2 uf[2] = { __half22float2(u.x), __half22float2(u.y) };
        half2 r[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            float a0 = act_limit * tanhf(gf[i].x / act_limit) * (1.0f / (1.0f + __expf(-gf[i].x)))
                     * (act_limit2 * tanhf(uf[i].x / act_limit2));
            float a1 = act_limit * tanhf(gf[i].y / act_limit) * (1.0f / (1.0f + __expf(-gf[i].y)))
                     * (act_limit2 * tanhf(uf[i].y / act_limit2));
            r[i] = __floats2half2_rn(a0, a1);
        }
        half4 a;
        a.x = r[0];
        a.y = r[1];
        const half* suh = (const half*) suh_d[(int) sel[j]];
        exl3_moe_had_in_128_v(a, a_had + off, suh + seg * 128, lane);
        return;
    }

    // act_mul_kernel_h<ACT_SILU>, per half2
    half2 xg[2] = { g.x, g.y };
    half2 yu[2] = { u.x, u.y };
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        half2 x2 = exl3_moe_silu_h2(xg[i]);
        half2 y2 = yu[i];
        if (act_limit != 0.0f)
        {
            y2 = __hmax2(y2, __float2half2_rn(-act_limit));
            y2 = __hmin2(y2, __float2half2_rn(act_limit));
            x2 = __hmin2(x2, __float2half2_rn(act_limit));
        }
        xg[i] = __hmul2(x2, y2);
    }
    half4 a;
    a.x = xg[0];
    a.y = xg[1];
    const half* suh = (const half*) suh_d[(int) sel[j]];
    exl3_moe_had_in_128_v(a, a_had + off, suh + seg * 128, lane);
}

// Gate|up (weighted = false: 2S slots, table split at S) or down (weighted: S slots)
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_moe_dec_dot
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const int64_t* __restrict__ sel,
    const half* __restrict__ weights,      // (S) for the weighted form, else nullptr
    const half* __restrict__ A_had,        // (slots, size_k)
    void* __restrict__ C,                  // (slots, size_n)
    const int size_k,
    const int size_n,
    const int S,
    const int E,
    const int num_tokens,
    const int core,
    const int tpb
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    const int n_segs = size_n / 128;
    const int js = j < S ? j : j - S;
    const int mat = (int) sel[js] + (j < S ? 0 : E);
    const int64_t row_off = (int64_t) j * size_n;

    if (weights)
    {
        const float w_scale = 0.088388347648f * __half2float(weights[j]);
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>
        (
            A_had + (int64_t) j * size_k, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            w_scale, pb->red_counters, S, size_n, num_tokens
        );
    }
    else
    {
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, 1>
        (
            A_had + (int64_t) j * size_k, size_k, (const uint16_t*) B_list[mat], size_k, n_tiles, tile_n,
            C, row_off, size_n, 1, (const half*) svh_list[mat],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb
        );
    }
}

struct Exl3MoeDecEnv
{
    int core;       // exl3_gemv_core_mode()
    int tiles_t;    // EXL3_GEMV_TILES_T: 0 unset, else 1 or EXL3_GEMV_TILES_TMAX
    int splitk_w;   // EXL3_GEMV_SPLITK_WARPS: 0 unset, else 4 / 8 / 16
    int stages;     // EXL3_MOE_DEC_STAGES
};

static const Exl3MoeDecEnv& exl3_moe_dec_env()
{
    static const Exl3MoeDecEnv e = []
    {
        Exl3MoeDecEnv r;
        r.core = exl3_gemv_core_mode();
        const char* tt = std::getenv("EXL3_GEMV_TILES_T");
        r.tiles_t = tt ? (atoi(tt) >= 2 ? EXL3_GEMV_TILES_TMAX : 1) : 0;
        const char* sw = std::getenv("EXL3_GEMV_SPLITK_WARPS");
        const int w = sw ? atoi(sw) : 0;
        r.splitk_w = (w == 4 || w == 8 || w == 16) ? w : 0;
        const char* st = std::getenv("EXL3_MOE_DEC_STAGES");
        r.stages = st ? atoi(st) : 15;
        return r;
    }();
    return e;
}

// exl3_gemv_mr_warps / exl3_gemv_splitk_warps with the cached override
static inline int exl3_moe_dec_warps(int size_k, int n_tiles, int bszm)
{
    if (n_tiles > EXL3_GEMV_SPLITK_MAX_TILES) return 4;
    const Exl3MoeDecEnv& e = exl3_moe_dec_env();
    if (e.splitk_w) return e.splitk_w;
    const int k_tiles = size_k / 16;
    const int blocks = n_tiles * (bszm > 0 ? bszm : 1);
    if (k_tiles <= 128) return 4;
    if (blocks >= 1024) return 4;
    if (blocks < 128 || k_tiles >= 1024) return 16;
    return 8;
}

// exl3_gemv_tiles_tpb with the cached override and multiprocessor count
static inline int exl3_moe_dec_tpb(int core, int device, int n_tiles, int bszm, int warps)
{
    if (core != EXL3_GEMV_CORE_TILES) return 1;
    const Exl3MoeDecEnv& e = exl3_moe_dec_env();
    if (e.tiles_t) return e.tiles_t;
    static std::atomic<int> mpc[64] = {};
    int sms = 20;
    if (device >= 0 && device < 64)
    {
        int v = mpc[device].load(std::memory_order_relaxed);
        if (!v)
        {
            if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, device) != hipSuccess || v <= 0)
            {
                (void) hipGetLastError();
                v = 20;
            }
            mpc[device].store(v, std::memory_order_relaxed);
        }
        sms = v;
    }
    const long waves_t2 = (long) (n_tiles / 2) * bszm * warps;
    return waves_t2 >= 1024L * sms / 20 ? 2 : 1;
}

static void exl3_moe_dec_launch_dot
(
    Exl3GemvMrParams* pb, const uintptr_t* B_list, const uintptr_t* svh_list, const int64_t* sel,
    const half* weights, const half* A_had, void* C, int size_k, int size_n, int S, int E,
    int num_tokens, int slots, int top_k, int K, int cb, bool c_fp32, int device, cudaStream_t stream
)
{
    const int n_tiles = size_n / 16;
    // One token's slots per matrix: the rule the separate per-matrix calls apply
    const int warps = exl3_moe_dec_warps(size_k, n_tiles, top_k);
    const int core = exl3_moe_dec_env().core;
    const int tpb = exl3_moe_dec_tpb(core, device, n_tiles, slots, warps);
    dim3 grid(n_tiles / tpb, slots);
    dim3 block(warps * 32);
    size_t smem = exl3_gemv_mr_smem_bytes(warps, 1);

    #define MOE_DEC_L3(bits_val, codebook, warps_val) \
        if (c_fp32) hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, true, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_had, C, size_k, size_n, S, E, num_tokens, core, tpb); \
        else hipLaunchKernelGGL((exl3_moe_dec_dot<bits_val, false, codebook, warps_val>), grid, block, smem, stream, \
            pb, B_list, svh_list, sel, weights, A_had, C, size_k, size_n, S, E, num_tokens, core, tpb);
    #define MOE_DEC_L2(bits_val, codebook) \
        switch (warps) { \
            case 4:  MOE_DEC_L3(bits_val, codebook, 4)  break; \
            case 8:  MOE_DEC_L3(bits_val, codebook, 8)  break; \
            case 16: MOE_DEC_L3(bits_val, codebook, 16) break; \
        }
    #define MOE_DEC_L1(bits_val) \
        switch (cb) { \
            case 0: MOE_DEC_L2(bits_val, 0) break; \
            case 1: MOE_DEC_L2(bits_val, 1) break; \
            case 2: MOE_DEC_L2(bits_val, 2) break; \
        }
    switch (K)
    {
        case 1: MOE_DEC_L1(1) break;
        case 2: MOE_DEC_L1(2) break;
        case 3: MOE_DEC_L1(3) break;
        case 4: MOE_DEC_L1(4) break;
        case 5: MOE_DEC_L1(5) break;
        case 6: MOE_DEC_L1(6) break;
        case 7: MOE_DEC_L1(7) break;
        case 8: MOE_DEC_L1(8) break;
        case EXL3_HALF_BITS(1): MOE_DEC_L2(EXL3_HALF_BITS(1), 2) break;
        case EXL3_HALF_BITS(2): MOE_DEC_L2(EXL3_HALF_BITS(2), 2) break;
        case EXL3_HALF_BITS(3): MOE_DEC_L2(EXL3_HALF_BITS(3), 2) break;
    }
    #undef MOE_DEC_L1
    #undef MOE_DEC_L2
    #undef MOE_DEC_L3
}

// Whether exl3_rocm_moe_decode takes a call of S slots (bsz * top_k) at these widths: the same bounds the
// op checks, for callers that fall back instead of raising
bool exl3_rocm_moe_decode_fits(int S, int Hi, int I, int Ho, int K_gu, int cb_gu, int K_d, int cb_d)
{
    return Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0
        && 2 * S <= 128 && 2 * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
        && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS
        && I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES
        && cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
        && exl3_gemv_mr_k_ok(K_gu, cb_gu) && exl3_gemv_mr_k_ok(K_d, cb_d);
}

// EXL3_MOE_DEC_STAGES: bit mask of the four launches below (1 had_gu, 2 gate|up dot, 4 had_act, 8 down dot),
// unset = all; a stage profiling hook. This op reads it, EXL3_GEMV_TILES_T, EXL3_GEMV_SPLITK_WARPS and the
// core selection (EXL3_ROCM_GEMV_TILES, EXL3_GEMV_LDS) once per process (exl3_moe_dec_env)

// cb: 0 = 3inst, 1 = mcg, 2 = mul1 (exl3_mgemm_gr's encoding). K: integer 1..8, or
// EXL3_HALF_BITS(k) = 16 + k for a k + 0.5 bpw mul1 matrix (the caller passes it only for
// half-rate layers, and only while EXL3_ROCM_HALF_GEMV is on)
void exl3_rocm_moe_decode_act
(
    const at::Tensor& y,            // (bsz, Hi) half
    const at::Tensor& sel,          // (bsz, top_k) int64
    const at::Tensor& weights,      // (bsz, top_k) half
    const at::Tensor& gu_trellis,   // (2E) int64 pointer tables, gate then up
    const at::Tensor& gu_suh,
    const at::Tensor& gu_svh,
    const at::Tensor& d_trellis,    // (E)
    const at::Tensor& d_suh,
    const at::Tensor& d_svh,
    at::Tensor& yh,                 // (>= 2S, Hi) half scratch
    at::Tensor& gu,                 // (>= 2S, I) half scratch
    at::Tensor& a_had,              // (>= S, I) half scratch
    at::Tensor& out,                // (>= S, Ho) float: rows 0..bsz-1 = routed sums
    int64_t K_gu,
    int64_t cb_gu,
    int64_t K_d,
    int64_t cb_d,
    double act_limit,
    int64_t act,
    double act_limit2
)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    TORCH_CHECK(act == 0 || (act == 1 && act_limit > 0.0 && act_limit2 > 0.0), "moe_decode: activation");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(weights, kHalf);
    TORCH_CHECK_DTYPE(yh, kHalf);
    TORCH_CHECK_DTYPE(gu, kHalf);
    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(y.is_contiguous() && sel.is_contiguous() && weights.is_contiguous(), "moe_decode: inputs must be contiguous");
    TORCH_CHECK(yh.is_contiguous() && gu.is_contiguous() && a_had.is_contiguous() && out.is_contiguous(), "moe_decode: buffers must be contiguous");

    const int bsz = (int) y.size(0);
    const int Hi = (int) y.size(-1);
    const int top_k = (int) sel.size(-1);
    const int S = bsz * top_k;
    const int E = (int) d_trellis.size(0);
    const int I = (int) gu.size(-1);
    const int Ho = (int) out.size(-1);
    TORCH_CHECK(sel.numel() == S && weights.numel() == S, "moe_decode: sel/weights shape");
    TORCH_CHECK(gu_trellis.size(0) == 2 * E && gu_suh.size(0) == 2 * E && gu_svh.size(0) == 2 * E, "moe_decode: gate|up tables must hold 2E entries");
    TORCH_CHECK(Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0, "moe_decode: dims must be multiples of 128");
    TORCH_CHECK(yh.numel() >= (int64_t) 2 * S * Hi && gu.numel() >= (int64_t) 2 * S * I
                && a_had.numel() >= (int64_t) S * I && out.numel() >= (int64_t) S * Ho, "moe_decode: scratch too small");
    TORCH_CHECK(2 * S <= 128 && 2 * S * (I / 128) <= EXL3_MGEMV_SEG_COUNTERS && Ho / 128 <= EXL3_MGEMV_RED_COUNTERS
                && S * (Ho / 128) <= EXL3_MGEMV_SEG_COUNTERS, "moe_decode: shape exceeds the arrival counters");
    TORCH_CHECK(I / 16 <= EXL3_GEMV_SPLITK_MAX_TILES && Ho / 16 <= EXL3_GEMV_SPLITK_MAX_TILES, "moe_decode: output too wide");
    TORCH_CHECK(cb_gu >= 0 && cb_gu <= 2 && cb_d >= 0 && cb_d <= 2
                && exl3_gemv_mr_k_ok((int) K_gu, (int) cb_gu) && exl3_gemv_mr_k_ok((int) K_d, (int) cb_d), "moe_decode: K/cb");

    int device = y.get_device();
    Exl3GemvMrParams* pb = exl3_gemv_mr_param_block(device, true);
    TORCH_CHECK(pb, "moe_decode: parameter block allocation failed");

    const int64_t* sel_p = (const int64_t*) sel.data_ptr();
    const int stages = exl3_moe_dec_env().stages;

    // 1. gate|up input rotation
    if (stages & 1)
    {
        int blocks = CEIL_DIVIDE(2 * S * (Hi / 128) * 32, 256);
        hipLaunchKernelGGL(exl3_moe_dec_had_gu, dim3(blocks), dim3(256), 0, stream,
            (const half*) y.data_ptr(), sel_p, (const uintptr_t*) gu_suh.data_ptr(),
            (half*) yh.data_ptr(), Hi, S, top_k, E);
    }
    // 2. gate|up GEMV, 2S slots
    if (stages & 2)
    exl3_moe_dec_launch_dot(pb, (const uintptr_t*) gu_trellis.data_ptr(), (const uintptr_t*) gu_svh.data_ptr(),
        sel_p, nullptr, (const half*) yh.data_ptr(), gu.data_ptr(), Hi, I, S, E, 1, 2 * S, top_k,
        (int) K_gu, (int) cb_gu, false, device, stream);
    // 3. activation + down input rotation
    if (stages & 4)
    {
        int blocks = CEIL_DIVIDE(S * (I / 128) * 32, 256);
        hipLaunchKernelGGL(exl3_moe_dec_had_act, dim3(blocks), dim3(256), 0, stream,
            (const half*) gu.data_ptr(), sel_p, (const uintptr_t*) d_suh.data_ptr(),
            (half*) a_had.data_ptr(), I, S, (float) act_limit, (int) act, (float) act_limit2);
    }
    // 4. down GEMV, weighted, grouped per token
    if (stages & 8)
    exl3_moe_dec_launch_dot(pb, (const uintptr_t*) d_trellis.data_ptr(), (const uintptr_t*) d_svh.data_ptr(),
        sel_p, (const half*) weights.data_ptr(), (const half*) a_had.data_ptr(), out.data_ptr(), I, Ho, S, 0, bsz,
        S, top_k, (int) K_d, (int) cb_d, true, device, stream);
    cuda_check(cudaPeekAtLastError());
}

void exl3_rocm_moe_decode
(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    at::Tensor& yh, at::Tensor& gu, at::Tensor& a_had, at::Tensor& out,
    int64_t K_gu, int64_t cb_gu, int64_t K_d, int64_t cb_d, double act_limit
)
{
    exl3_rocm_moe_decode_act(y, sel, weights, gu_trellis, gu_suh, gu_svh, d_trellis, d_suh, d_svh,
                             yh, gu, a_had, out, K_gu, cb_gu, K_d, cb_d, act_limit, 0, 0.0);
}
