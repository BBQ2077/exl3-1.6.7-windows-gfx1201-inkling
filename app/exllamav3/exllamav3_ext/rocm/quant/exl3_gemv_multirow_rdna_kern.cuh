#pragma once

// Kernel templates of the multi-row GEMV (exl3_gemv_multirow_rdna.cu), shared by the entry-point
// TU and the per-bit-width instantiation TUs (exl3_gemv_multirow_rdna_k*.cu). Every kernel here is
// a static template: each TU instantiates only the widths it launches.

#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../../util.h"
#include "../../util.cuh"
#include "../../graph.cuh"
#include "exl3_mgemv_rdna.cuh"
#include "exl3_gemv_kernel_rdna.cuh"
#include "exl3_gemv_multirow_rdna.cuh"

#include <cstdlib>
#include <mutex>
#include <atomic>
#include <cstring>

// -----------------------------------------------------------------------------
// Per-device parameter block: the patchable pointers the dot kernels read
// (republished by the rotation kernels, which host the graph sites) and the
// fused epilogue's arrival counters, [slot][segment], self-resetting.
// -----------------------------------------------------------------------------
struct Exl3GemvMrParams
{
    const uint16_t* B;      // single-matrix
    void* C;
    half* A_had;
    const half* svh;
    void* Cm;               // multi-matrix
    const int64_t* indices;
    const half* weights;
    int seg_counters[EXL3_MGEMV_SEG_COUNTERS];
    int red_counters[EXL3_MGEMV_RED_COUNTERS];   // weighted reduce, per output segment
};

// =============================================================================
// Multi-row dot core: exl3_gemv_dot_tile_direct with M rows per warp
// =============================================================================
// Same B path, same per-row fdot2 chain and the same quad reduction as the
// m == 1 core, so each row is bit-identical to it. A is the slab's rotated
// rows, lda halves apart, rows_valid of them (<= M): rows past that re-read
// the last valid row rather than memory beyond the slab (their outputs are
// discarded). out[r] is row r's column-lane value (lanes 0-15).

template <int bits, int cb, int M>
__device__ __forceinline__ void exl3_gemv_dot_tile_direct_mr
(
    const half* __restrict__ A,
    const int lda,
    const uint16_t* __restrict__ B,
    const int n_tiles,
    const int tile_n,
    const int lane,
    const int kb_begin,
    const int kb_end,
    float* out,
    const int rows_valid = M
)
{
    constexpr int tile_elements = Exl3Width<bits>::tile_u16;   // 16 * bits (integer K)
    const int r0 = (lane & 3) * 2;
    const int row_last = rows_valid - 1;
    int a_row[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) a_row[r] = (r < row_last ? r : row_last) * lda;

    float accA[M], accB[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) { accA[r] = 0.0f; accB[r] = 0.0f; }

    for (int k_tile = kb_begin; k_tile < kb_end; k_tile++)
    {
        const uint32_t* b_ptr = (const uint32_t*)
            (B + (k_tile * n_tiles + tile_n) * tile_elements);

        FragB frag0, frag1;
        dq_dispatch<Exl3Width<bits>::ka, cb, Exl3Width<bits>::half>(b_ptr, lane << 3, frag0, frag1);

        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            const half2* a2 = (const half2*) (A + a_row[r] + k_tile * 16);
            half2 a01 = a2[r0 >> 1];
            half2 a89 = a2[(r0 >> 1) + 4];
            accA[r] = exl3_fdot2(a01, frag0[0], accA[r]);
            accA[r] = exl3_fdot2(a89, frag0[1], accA[r]);
            accB[r] = exl3_fdot2(a01, frag1[0], accB[r]);
            accB[r] = exl3_fdot2(a89, frag1[1], accB[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        accA[r] += __shfl_xor(accA[r], 1, 32);
        accA[r] += __shfl_xor(accA[r], 2, 32);
        accB[r] += __shfl_xor(accB[r], 1, 32);
        accB[r] += __shfl_xor(accB[r], 2, 32);
        float vA = __shfl(accA[r], (lane & 7) * 4, 32);
        float vB = __shfl(accB[r], (lane & 7) * 4, 32);
        out[r] = (lane & 8) ? vB : vA;
    }
}

// Split-K form: the m == 1 chunking and reduction order (exl3_gemv_dot_tile_
// splitk), M rows wide. sh_red holds WARPS_PER_BLOCK * M * 16 floats. Every
// thread of the block enters; out is meaningful for warp 0, lanes 0-15.
template <int bits, int cb, int WARPS_PER_BLOCK, int M>
__device__ __forceinline__ void exl3_gemv_dot_tile_splitk_mr
(
    const half* __restrict__ A,
    const int lda,
    const uint16_t* __restrict__ B,
    const int size_k,
    const int n_tiles,
    const int tile_n,
    const int warp_id,
    const int lane,
    float* sh_red,
    float* out
)
{
    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = warp_id * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    float acc[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) acc[r] = 0.0f;
    if (kb0 < kb1)
        exl3_gemv_dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles, tile_n, lane, kb0, kb1, acc);

    if (lane < 16)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r) sh_red[(warp_id * M + r) * 16 + lane] = acc[r];
    }
    __syncthreads();

    if (warp_id == 0 && lane < 16)
    {
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w)
                total += sh_red[(w * M + r) * 16 + lane];
            out[r] = total;
        }
    }
}

static inline size_t exl3_gemv_mr_smem_bytes(int warps, int M)
{
    return (size_t) warps * M * EXL3_GEMV_TILES_TMAX * 16 * sizeof(float);
}

// =============================================================================
// Multi-row fused output epilogue: the m == 1 handshake, m row segments
// =============================================================================
// Entered by the warp holding the tile's M rows in acc (lanes 0-15); stores
// rows < rows_valid, arrives once per tile, and as the last of the segment's
// 8 tiles rotates each valid row's segment in place with the shared helper --
// per row the arithmetic of the m == 1 epilogue exactly.

template <bool c_fp32, int M>
__device__ __forceinline__ void exl3_gemv_fused_epilogue_mr
(
    const float* acc,
    void* Cb,
    const int64_t row_off,       // slab base within Cb (j * m * n, or 0 for list outputs)
    const int ldc,               // row stride of C
    const int rows_valid,        // m (<= M)
    const int tile_n,
    const int lane,
    const half* __restrict__ svh,
    int* seg_counter
)
{
    if (lane < 16)
    {
        // Predicated rather than an early break: the break form stops the full unroll at M = 32, which
        // leaves acc dynamically indexed (in scratch)
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            if (r >= rows_valid) continue;
            const int64_t out_idx = row_off + (int64_t) r * ldc + tile_n * 16 + lane;
            if constexpr (c_fp32)
                ((float*) Cb)[out_idx] = acc[r];
            else
                ((half*) Cb)[out_idx] = __float2half(acc[r]);
        }
    }

    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != 7) return;

    __threadfence();
    if (lane == 0) *seg_counter = 0;
    const int seg = tile_n / 8;
    const float r_scale = 0.088388347648f;  // 1/sqrt(128)
    #pragma unroll
    for (int r = 0; r < M; ++r)
    {
        if (r >= rows_valid) break;
        const int64_t seg_off = row_off + (int64_t) r * ldc + (int64_t) seg * 128;
        if constexpr (c_fp32)
            exl3_gemv_had_out_128_f(((float*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
        else
            exl3_gemv_had_out_128_h(((half*) Cb) + seg_off, svh + seg * 128, r_scale, lane);
    }
}

// Weighted form, skipped slot: exl3_gemv_fused_epilogue with a zero tile and no
// rotation (the whole segment is zero, and so is its rotation), then the same
// reduction arrival -- and, as the last rotated slot, the same grouped sum.
template <bool c_fp32>
__device__ __forceinline__ void exl3_gemv_mr_zero_epilogue
(
    void* Cb,
    const int64_t row_off,
    const int size_n,
    const int tile_n,
    const int lane,
    int* seg_counter,
    int* red_counter,
    const int red_target,
    const int num_tokens
)
{
    if (lane < 16)
    {
        const int64_t out_idx = row_off + tile_n * 16 + lane;
        if constexpr (c_fp32) ((float*) Cb)[out_idx] = 0.0f;
        else                  ((half*) Cb)[out_idx] = __float2half(0.0f);
    }
    __threadfence();
    int old = 0;
    if (lane == 0) old = atomicAdd(seg_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != 7) return;
    __threadfence();
    if (lane == 0) *seg_counter = 0;

    __threadfence();
    if (lane == 0) old = atomicAdd(red_counter, 1);
    old = __shfl(old, 0, 32);
    if (old != red_target - 1) return;
    __threadfence();
    if (lane == 0) *red_counter = 0;
    const int seg = tile_n / 8;
    const int stride = red_target / num_tokens;
    const int col0 = seg * 128 + lane;
    for (int t = 0; t < num_tokens; ++t)
    {
        if constexpr (c_fp32)
        {
            const float* C_ = ((const float*) Cb) + (int64_t) t * stride * size_n + col0;
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int jj = 0; jj < stride; ++jj)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] += C_[c * 32];
                C_ += size_n;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                ((float*) Cb)[(int64_t) t * size_n + col0 + c * 32] = sum[c];
        }
        else
        {
            const half* C_ = ((const half*) Cb) + (int64_t) t * stride * size_n + col0;
            half sum[4] = {};
            for (int jj = 0; jj < stride; ++jj)
            {
                #pragma unroll
                for (int c = 0; c < 4; ++c) sum[c] = __hadd(sum[c], C_[c * 32]);
                C_ += size_n;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                ((half*) Cb)[(int64_t) t * size_n + col0 + c * 32] = sum[c];
        }
    }
}

// =============================================================================
// Kernel 2: the split-K GEMV, M rows per warp, fused output epilogue
// =============================================================================
// Grid (n_tiles, bszm); one block per (slot, N-tile). Both forms share the body.

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
__device__ __forceinline__ void exl3_gemv_mr_body
(
    const half* __restrict__ A,     // this slab's rotated rows
    const int lda,
    const uint16_t* __restrict__ B,
    const int size_k,
    const int n_tiles_j,
    const int tile_n,               // first of the block's tpb tiles
    void* Cb,
    const int64_t row_off,
    const int ldc,
    const int rows_valid,
    const half* __restrict__ svh,
    int* seg_counters,              // this slot's counters, indexed by segment
    const int warp_id,
    const int lane,
    const int core,
    const int tpb,
    const float w_scale = 0.0f,        // weighted form (M == 1): 1/sqrt(128) * weights[orig_pos]
    int* red_counters = nullptr,       // weighted form: per-segment rotated-slot counters
    const int red_target = 0,          // weighted form: packed slot count
    const int size_n = 0,              // weighted form: row stride of C (reduction)
    const int num_tokens = 1
)
{
    extern __shared__ char shared_mem[];
    float* sh_red = (float*) shared_mem;

    // tpb adjacent N-tiles per block with the tiles core (1 otherwise); each
    // tile's rows keep the one-tile chain and reduction order
    constexpr int T = EXL3_GEMV_TILES_TMAX;
    float acc[T * M];
    exl3_gemv_dot_tile_splitk_t<bits, cb, WARPS_PER_BLOCK, M, false, T>
    (
        core, tpb, A, lda, B, size_k, n_tiles_j, tile_n, warp_id, lane, sh_red, acc,
        [&](int tn, int k0, int k1, float* o)
        {
            exl3_gemv_dot_tile_direct_mr<bits, cb, M>(A, lda, B, n_tiles_j, tn, lane, k0, k1, o, rows_valid);
        },
        rows_valid
    );
    if (warp_id != 0) return;
    if constexpr (M == 1)
    {
        if (red_counters)
        {
            // Weighted reduce: exactly exl3_mgemv_store_or_fuse's fused call
            for (int t = 0; t < tpb; ++t)
                exl3_gemv_fused_epilogue<c_fp32>
                (
                    acc[t], Cb, row_off, size_n, tile_n + t, lane, svh, w_scale,
                    seg_counters + (tile_n + t) / 8, red_counters + (tile_n + t) / 8,
                    red_target, num_tokens
                );
            return;
        }
    }
    for (int t = 0; t < tpb; ++t)
        exl3_gemv_fused_epilogue_mr<c_fp32, M>
        (
            acc + t * M, Cb, row_off, ldc, rows_valid, tile_n + t, lane, svh,
            seg_counters + (tile_n + t) / 8
        );
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_dot_single
(
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m,
    const int core,
    const int tpb
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;
    exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
    (
        pb->A_had, size_k, pb->B, size_k, n_tiles, tile_n,
        pb->C, 0, size_n, size_m, pb->svh,
        pb->seg_counters, warp_id, lane, core, tpb
    );
}

// =============================================================================
// Kernel 2w: the m <= 32 GEMV on gfx12 WMMA (EXL3_GEMV_WMMA=1)
// =============================================================================
// The fdot2 cores above spend one dot2 per row per weight pair, so an 8-row call
// (a DFlash2 verify) costs ~1.4-1.9x a 1-row call although it reads the same
// trellis. Here each 16x16 tile is still decoded once (dq_dispatch, 8 weights per
// lane), then one v_wmma_f32_16x16x16_f16 takes all rows.
//
// Layout. dq_dispatch leaves lane l = 4g + q holding, for column g, k = 2q + {0,1}
// and 2q + 8 + {0,1}, and the same for column g + 8 (the mma.m16n8k16 B order).
// The decoded tile goes to a per-wave LDS slot in that order: half j of lane l at
// index 8l + j, column n's values at 32(n & 7) + 4(n >> 3) + 8q + {0..3}. gfx12
// WMMA wants lane L to hold column L & 15 for 8 K values, lanes L and L ^ 16
// splitting the 16. K order inside a tile is free as long as A and B agree, so
// lane L takes q = 2h, 2h + 1 (h = L >> 4): two contiguous 4-half runs at
// 32(n & 7) + 4(n >> 3) + 16h + {0, 8}, i.e. k = 4h + {0,1,8,9,2,3,10,11} for
// every column. A is loaded in that same k order. The accumulator then holds
// D[row 8(L >> 4) + i][col L & 15] (probed on gfx1201): lanes 0-15 carry rows
// 0-7 of their column, lanes 16-31 rows 8-15. Reduce both halves into
// lanes 0-15 before the row-wise fused epilogue. The <=8 specialization
// retains the original scratch size and accumulator count.
//
// M = 32 (a batched verify at bsz 4 x 8 rows) runs two 16-row M tiles: each
// decoded B tile is read from LDS once and feeds two WMMAs, one per tile of A
// (rows 0-15, rows 16-31), so the trellis is still decoded once per tile. Each
// output element's K order (warp chunk, U batch, WMMA) is the same for every
// M, so a row's result does not depend on the row tile it ran in. The
// cross-wave reduction scratch (WARPS x 32 x 16 floats) reuses the B staging
// slots after a block barrier; stacked, the two would fill the 64 KB
// workgroup limit at 16 waves.
//
// fp32 accumulation inside the WMMA differs in order from the fdot2 chain, so
// results match the m == 1 path to rounding, not bit for bit.

typedef _Float16 exl3_h8 __attribute__((ext_vector_type(8)));
typedef float exl3_f8 __attribute__((ext_vector_type(8)));

static inline int exl3_gemv_wmma_m(int rows)
{
    return rows <= 8 ? 8 : (rows <= 16 ? 16 : (rows <= 32 ? 32 : 64));
}

static inline size_t exl3_gemv_wmma_smem_bytes(int warps, int u, int rows)
{
    const int M = exl3_gemv_wmma_m(rows);
    const size_t sb = (size_t) warps * u * 256 * sizeof(half);
    const size_t red = (size_t) warps * M * 16 * sizeof(float);
    return M == 32 ? (sb > red ? sb : red) : sb + red;   // M == 32 aliases the two (see the body)
}

// One k-tile's B round trip through this wave's LDS slot and its WMMA (see the layout note above)
__device__ __forceinline__ void exl3_gemv_wmma_tile
(
    half* sb, FragB f0, FragB f1, const half* a_ptr, bool row_ok, int lane, int b_off, exl3_f8& c
)
{
    union { uint4 u; half2 h2[4]; } w;
    w.h2[0] = f0[0]; w.h2[1] = f0[1]; w.h2[2] = f1[0]; w.h2[3] = f1[1];
    *((uint4*) (sb + lane * 8)) = w.u;

    union { uint2 u[2]; exl3_h8 v; } a = {};
    if (row_ok)
    {
        const uint2 lo = *((const uint2*) a_ptr);         // k = 4h + 0..3
        const uint2 hi = *((const uint2*) (a_ptr + 8));   // k = 4h + 8..11
        a.u[0] = make_uint2(lo.x, hi.x);                  // -> k = 4h + {0,1,8,9,2,3,10,11}
        a.u[1] = make_uint2(lo.y, hi.y);
    }

    __syncwarp();   // wave-scope LDS fence + barrier (the bare barrier does not order LDS)
    union { uint2 u[2]; exl3_h8 v; } b;
    b.u[0] = *((const uint2*) (sb + b_off));
    b.u[1] = *((const uint2*) (sb + b_off + 8));
    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.v, b.v, c);
}

// exl3_gemv_wmma_tile with two 16-row M tiles of A (rows 0-15 into c0, rows 16-31 into c1) on one B tile
__device__ __forceinline__ void exl3_gemv_wmma_tile2
(
    half* sb, FragB f0, FragB f1, const half* a_ptr0, const half* a_ptr1, bool row_ok0, bool row_ok1,
    int lane, int b_off, exl3_f8& c0, exl3_f8& c1
)
{
    union { uint4 u; half2 h2[4]; } w;
    w.h2[0] = f0[0]; w.h2[1] = f0[1]; w.h2[2] = f1[0]; w.h2[3] = f1[1];
    *((uint4*) (sb + lane * 8)) = w.u;

    union AV { uint2 u[2]; exl3_h8 v; };
    AV a0 = {}, a1 = {};
    if (row_ok0)
    {
        const uint2 lo = *((const uint2*) a_ptr0);
        const uint2 hi = *((const uint2*) (a_ptr0 + 8));
        a0.u[0] = make_uint2(lo.x, hi.x);
        a0.u[1] = make_uint2(lo.y, hi.y);
    }
    if (row_ok1)
    {
        const uint2 lo = *((const uint2*) a_ptr1);
        const uint2 hi = *((const uint2*) (a_ptr1 + 8));
        a1.u[0] = make_uint2(lo.x, hi.x);
        a1.u[1] = make_uint2(lo.y, hi.y);
    }

    __syncwarp();
    union { uint2 u[2]; exl3_h8 v; } b;
    b.u[0] = *((const uint2*) (sb + b_off));
    b.u[1] = *((const uint2*) (sb + b_off + 8));
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0.v, b.v, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1.v, b.v, c1);
}

// exl3_gemv_wmma_tile2 with four 16-row M tiles of A (rows 0-63) on one B tile
__device__ __forceinline__ void exl3_gemv_wmma_tile4
(
    half* sb, FragB f0, FragB f1,
    const half* a_ptr0, const half* a_ptr1, const half* a_ptr2, const half* a_ptr3,
    bool row_ok0, bool row_ok1, bool row_ok2, bool row_ok3,
    int lane, int b_off, exl3_f8& c0, exl3_f8& c1, exl3_f8& c2, exl3_f8& c3
)
{
    union { uint4 u; half2 h2[4]; } w;
    w.h2[0] = f0[0]; w.h2[1] = f0[1]; w.h2[2] = f1[0]; w.h2[3] = f1[1];
    *((uint4*) (sb + lane * 8)) = w.u;

    union AV { uint2 u[2]; exl3_h8 v; };
    AV a0 = {}, a1 = {}, a2 = {}, a3 = {};
    if (row_ok0)
    {
        const uint2 lo = *((const uint2*) a_ptr0);
        const uint2 hi = *((const uint2*) (a_ptr0 + 8));
        a0.u[0] = make_uint2(lo.x, hi.x);
        a0.u[1] = make_uint2(lo.y, hi.y);
    }
    if (row_ok1)
    {
        const uint2 lo = *((const uint2*) a_ptr1);
        const uint2 hi = *((const uint2*) (a_ptr1 + 8));
        a1.u[0] = make_uint2(lo.x, hi.x);
        a1.u[1] = make_uint2(lo.y, hi.y);
    }
    if (row_ok2)
    {
        const uint2 lo = *((const uint2*) a_ptr2);
        const uint2 hi = *((const uint2*) (a_ptr2 + 8));
        a2.u[0] = make_uint2(lo.x, hi.x);
        a2.u[1] = make_uint2(lo.y, hi.y);
    }
    if (row_ok3)
    {
        const uint2 lo = *((const uint2*) a_ptr3);
        const uint2 hi = *((const uint2*) (a_ptr3 + 8));
        a3.u[0] = make_uint2(lo.x, hi.x);
        a3.u[1] = make_uint2(lo.y, hi.y);
    }

    __syncwarp();
    union { uint2 u[2]; exl3_h8 v; } b;
    b.u[0] = *((const uint2*) (sb + b_off));
    b.u[1] = *((const uint2*) (sb + b_off + 8));
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0.v, b.v, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1.v, b.v, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a2.v, b.v, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a3.v, b.v, c3);
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int U, int M>
__device__ __forceinline__ void exl3_gemv_wmma_body
(
    const half* __restrict__ A,     // this slab's rotated rows, size_k apart
    const uint16_t* __restrict__ B, // the matrix's trellis
    const int n_tiles,              // N-tiles of this matrix
    const int tile_n,
    const int size_k,
    void* Cb,
    const int64_t row_off,
    const int ldc,
    const int size_m,
    const half* __restrict__ svh,
    int* seg_counters               // this slot's counters, indexed by segment
)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(M == 8 || M == 16 || M == 32 || M == 64, "WMMA GEMV row tile");
    constexpr int MT = M == 8 ? 1 : M / 16;   // 16-row WMMA M tiles
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    extern __shared__ char shared_mem[];
    half* sb = ((half*) shared_mem) + warp_id * U * 256;
    // M == 32: the reduction scratch overlays the B slots, written only after a block barrier
    float* sh_red = M == 32 ? (float*) shared_mem
                            : (float*) (shared_mem + WARPS_PER_BLOCK * U * 256 * sizeof(half));

    constexpr int tile_elements = Exl3Width<bits>::tile_u16;

    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = warp_id * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    const int h = lane >> 4;
    const int r = lane & 15;
    // Lane row per M tile: 16 mt + r
    bool row_ok[MT];
    const half* a_row[MT];
    uint32_t a_off[MT];
    // A for the unrolled loop: wave-uniform base + constant 32-bit lane offset (global_load saddr form). Rows
    // past size_m read row 0: they only land in output rows the epilogue never stores, so no branch is needed.
    typedef __attribute__((address_space(1))) const uint2 exl3_g_u2;
    exl3_g_char* a_g = (exl3_g_char*) (const char*) exl3_uni_ptr(A);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
    {
        const int row = 16 * mt + r;
        row_ok[mt] = row < size_m;
        a_row[mt] = A + (int64_t) (row_ok[mt] ? row : 0) * size_k + 4 * h;
        a_off[mt] = (uint32_t) (((row_ok[mt] ? row : 0) * size_k + 4 * h) * sizeof(half));
    }
    const int b_off = 32 * (r & 7) + 4 * (r >> 3) + 16 * h;   // r doubles as the column for B

    // Trellis through the RDNA tiles core's decoder (exl3_gemv_tiles_rdna.cuh): per-lane raw-word plan computed
    // once, wave-uniform tile base + constant lane offsets (global_load saddr form), full-rate hash and byte sum.
    // It leaves frag0/frag1 exactly as dq_dispatch would, so the LDS layout above is unchanged.
    constexpr int R = Exl3LanePlan<bits>::R;
    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    uint32_t off[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) off[i] = lp.off[i];
    const uint32_t b_stride = (uint32_t) exl3_uni(n_tiles) * tile_bytes;
    exl3_g_char* b_c = (exl3_g_char*) (const char*) exl3_uni_ptr(B)
                       + ((size_t) exl3_uni(kb0) * exl3_uni(n_tiles) + exl3_uni(tile_n)) * tile_bytes;

    // One accumulator per unrolled tile so the U WMMAs of a batch do not wait on each other; the A loads and
    // trellis loads of the batch are all issued before the first decode
    exl3_f8 cu[MT][U];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int u = 0; u < U; ++u) cu[mt][u] = exl3_f8{};
    int kt = exl3_uni(kb0);
    const int kend = exl3_uni(kb1);
    for (; kt + U <= kend; kt += U)
    {
        #pragma unroll
        for (int i = 0; i < R; ++i) exl3_opaque(off[i]);
        uint32_t raw[U][R];
        #pragma unroll
        for (int u = 0; u < U; ++u)
            #pragma unroll
            for (int i = 0; i < R; ++i)
                raw[u][i] = exl3_ld_g(b_c + (size_t) u * b_stride, off[i]);
        union AV { uint2 u2[2]; exl3_h8 v; };
        AV av[MT][U];
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
        {
            exl3_opaque(a_off[mt]);
            #pragma unroll
            for (int u = 0; u < U; ++u)
            {
                exl3_g_char* ap = a_g + (size_t) (kt + u) * 32;
                const uint2 lo = *(exl3_g_u2*) (ap + a_off[mt]);          // k = 4h + 0..3
                const uint2 hi = *(exl3_g_u2*) (ap + a_off[mt] + 16);     // k = 4h + 8..11
                av[mt][u].u2[0] = make_uint2(lo.x, hi.x);                 // -> k = 4h + {0,1,8,9,2,3,10,11}
                av[mt][u].u2[1] = make_uint2(lo.y, hi.y);
            }
        }
        #pragma unroll
        for (int u = 0; u < U; ++u)
        {
            FragB f0, f1;
            exl3_dq_tile_decode<bits, cb>(raw[u], lp, f0, f1);
            union { uint4 u4; half2 h2[4]; } w;
            w.h2[0] = f0[0]; w.h2[1] = f0[1]; w.h2[2] = f1[0]; w.h2[3] = f1[1];
            *((uint4*) (sb + u * 256 + lane * 8)) = w.u4;
        }
        __syncwarp();
        #pragma unroll
        for (int u = 0; u < U; ++u)
        {
            union { uint2 u2[2]; exl3_h8 v; } b;
            b.u2[0] = *((const uint2*) (sb + u * 256 + b_off));
            b.u2[1] = *((const uint2*) (sb + u * 256 + b_off + 8));
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                cu[mt][u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt][u].v, b.v, cu[mt][u]);
        }
        __syncwarp();
        b_c += (size_t) U * b_stride;
    }
    for (; kt < kend; ++kt)
    {
        uint32_t raw[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) raw[i] = exl3_ld_g(b_c, off[i]);
        FragB f0, f1;
        exl3_dq_tile_decode<bits, cb>(raw, lp, f0, f1);
        if constexpr (MT == 1)
            exl3_gemv_wmma_tile(sb, f0, f1, a_row[0] + kt * 16, row_ok[0], lane, b_off, cu[0][0]);
        else if constexpr (MT == 2)
            exl3_gemv_wmma_tile2(sb, f0, f1, a_row[0] + kt * 16, a_row[1] + kt * 16, row_ok[0], row_ok[1],
                                 lane, b_off, cu[0][0], cu[1][0]);
        else
            exl3_gemv_wmma_tile4(sb, f0, f1, a_row[0] + kt * 16, a_row[1] + kt * 16,
                                 a_row[2] + kt * 16, a_row[3] + kt * 16,
                                 row_ok[0], row_ok[1], row_ok[2], row_ok[3],
                                 lane, b_off, cu[0][0], cu[1][0], cu[2][0], cu[3][0]);
        __syncwarp();
        b_c += b_stride;
    }
    exl3_f8 c[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
    {
        c[mt] = cu[mt][0];
        #pragma unroll
        for (int u = 1; u < U; ++u) c[mt] += cu[mt][u];
    }

    // Lane (r, h) of M tile mt holds rows 16 mt + 8 h + i of column r; at M == 8 only h == 0 is real
    if constexpr (M == 32) __syncthreads();   // every wave is done with its B slot before sh_red overlays it
    if (M > 8 || lane < 16)
    {
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                sh_red[(warp_id * M + 16 * mt + 8 * h + i) * 16 + r] = c[mt][i];
    }
    __syncthreads();
    if (warp_id != 0) return;

    float acc[M];
    #pragma unroll
    for (int i = 0; i < M; ++i)
    {
        float t = 0.0f;
        if (lane < 16)
        {
            #pragma unroll
            for (int w = 0; w < WARPS_PER_BLOCK; ++w) t += sh_red[(w * M + i) * 16 + lane];
        }
        acc[i] = t;
    }
    exl3_gemv_fused_epilogue_mr<c_fp32, M>
    (
        acc, Cb, row_off, ldc, size_m, tile_n, lane, svh, seg_counters + tile_n / 8
    );
#else
    __builtin_trap();
#endif
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int U, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_wmma_dot_single
(
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m
)
{
    exl3_gemv_wmma_body<bits, c_fp32, cb, WARPS_PER_BLOCK, U, M>
    (
        pb->A_had, pb->B, size_n / 16, blockIdx.x, size_k,
        pb->C, 0, size_n, size_m, pb->svh, pb->seg_counters
    );
}

// Multi-matrix form (exl3_gemv_mr_dot_multi's unweighted path): blockIdx.y is the slot
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int U, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_wmma_dot_multi
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list
)
{
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x;
    int orig_pos;
    const int mat_index = exl3_mgemv_mat_index(pb->indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;   // block-uniform
    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    if (tile_n >= n_j / 16) return;   // block-uniform
    exl3_gemv_wmma_body<bits, c_fp32, cb, WARPS_PER_BLOCK, U, M>
    (
        A_had + (int64_t) j * size_m * size_k, (const uint16_t*) B_list[mat_index], n_j / 16, tile_n, size_k,
        c_list ? c_list[mat_index] : pb->Cm,
        c_list ? 0 : (int64_t) j * size_m * size_n,
        c_list ? n_j : size_n,
        size_m, (const half*) svh_list[mat_index], pb->seg_counters + j * (size_n / 128)
    );
}

// =============================================================================
// Kernel 2t: kernel 2w with TN adjacent N-tiles per block (EXL3_GEMV_WMMA_TN = 2 or 4)
// =============================================================================
// Kernel 2w gives each block one 16-column N-tile, so every block streams the whole rotated
// activation slab (M x K halves) through the caches: down_proj (320 N-tiles) reads A 320 times,
// at M = 32 about 16x the bytes of the trellis it decodes. Here a block takes TN adjacent
// N-tiles; each wave loads its A fragments once per k-tile and runs them against the TN decoded
// B tiles, so A traffic drops by TN. Each trellis tile is still decoded once.
//
// U (k-tiles per batch) is fixed by TN and M: TN x U B slots per wave, the same LDS as kernel
// 2w at U = 4. Per output element the K order (warp chunk, U batch, WMMA) is the same for every
// M <= 32, so rows keep the row-tile invariance of kernel 2w; results match kernel 2w to
// rounding. The reduction scratch (WARPS x M x 16 floats) overlays the B slots after a block
// barrier and is filled and drained once per N-tile.

template <int TN, int M>
struct Exl3WmmaTnU { static constexpr int value = (TN == 2 && M <= 32) ? 2 : 1; };

// N-tiles per block for kernel 2t: 1 (off, kernel 2w), 2 or 4
static inline int exl3_gemv_wmma_tn()
{
    const char* env = std::getenv("EXL3_GEMV_WMMA_TN");   // read per call: tests toggle it at runtime
    int v = env ? atoi(env) : 1;
    return v >= 4 ? 4 : (v >= 2 ? 2 : 1);
}

static inline size_t exl3_gemv_wmma_tn_smem_bytes(int warps, int tn, int rows)
{
    const int M = exl3_gemv_wmma_m(rows);
    const int u = (tn == 2 && M <= 32) ? 2 : 1;
    const size_t sb = (size_t) warps * tn * u * 256 * sizeof(half);
    const size_t red = (size_t) warps * M * 16 * sizeof(float);
    return sb > red ? sb : red;
}

// One batch of UU k-tiles from kt against the block's TN N-tiles
template <int bits, int cb, int MT, int TN, int U, int UU>
__device__ __forceinline__ void exl3_gemv_wmma_tn_batch
(
    exl3_g_char* b_c,
    const uint32_t b_stride,
    const uint32_t (&off)[Exl3LanePlan<bits>::R],
    const Exl3LanePlan<bits>& lp,
    exl3_g_char* a_g,
    const uint32_t (&a_off)[MT],
    const int kt,
    half* sb,
    const int lane,
    const int b_off,
    exl3_f8 (&cu)[TN][MT][U]
)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    typedef __attribute__((address_space(1))) const uint2 exl3_g_u2;
    constexpr int R = Exl3LanePlan<bits>::R;
    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    uint32_t raw[TN][UU][R];
    #pragma unroll
    for (int t = 0; t < TN; ++t)
        #pragma unroll
        for (int u = 0; u < UU; ++u)
            #pragma unroll
            for (int i = 0; i < R; ++i)
                raw[t][u][i] = exl3_ld_g(b_c + (size_t) u * b_stride + t * tile_bytes, off[i]);
    union AV { uint2 u2[2]; exl3_h8 v; };
    AV av[MT][UU];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
    {
        #pragma unroll
        for (int u = 0; u < UU; ++u)
        {
            exl3_g_char* ap = a_g + (size_t) (kt + u) * 32;
            const uint2 lo = *(exl3_g_u2*) (ap + a_off[mt]);          // k = 4h + 0..3
            const uint2 hi = *(exl3_g_u2*) (ap + a_off[mt] + 16);     // k = 4h + 8..11
            av[mt][u].u2[0] = make_uint2(lo.x, hi.x);                 // -> k = 4h + {0,1,8,9,2,3,10,11}
            av[mt][u].u2[1] = make_uint2(lo.y, hi.y);
        }
    }
    #pragma unroll
    for (int t = 0; t < TN; ++t)
        #pragma unroll
        for (int u = 0; u < UU; ++u)
        {
            FragB f0, f1;
            exl3_dq_tile_decode<bits, cb>(raw[t][u], lp, f0, f1);
            union { uint4 u4; half2 h2[4]; } w;
            w.h2[0] = f0[0]; w.h2[1] = f0[1]; w.h2[2] = f1[0]; w.h2[3] = f1[1];
            *((uint4*) (sb + (t * U + u) * 256 + lane * 8)) = w.u4;
        }
    __syncwarp();
    #pragma unroll
    for (int t = 0; t < TN; ++t)
        #pragma unroll
        for (int u = 0; u < UU; ++u)
        {
            union { uint2 u2[2]; exl3_h8 v; } b;
            b.u2[0] = *((const uint2*) (sb + (t * U + u) * 256 + b_off));
            b.u2[1] = *((const uint2*) (sb + (t * U + u) * 256 + b_off + 8));
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                cu[t][mt][u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt][u].v, b.v, cu[t][mt][u]);
        }
    __syncwarp();
#endif
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, int TN>
__device__ __forceinline__ void exl3_gemv_wmma_tn_body
(
    const half* __restrict__ A,     // this slab's rotated rows, size_k apart
    const uint16_t* __restrict__ B, // the matrix's trellis
    const int n_tiles,              // N-tiles of this matrix
    const int tile_n0,              // first of the block's TN tiles
    const int size_k,
    void* Cb,
    const int64_t row_off,
    const int ldc,
    const int size_m,
    const half* __restrict__ svh,
    int* seg_counters               // this slot's counters, indexed by segment
)
{
#if defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(M == 8 || M == 16 || M == 32 || M == 64, "WMMA GEMV row tile");
    static_assert(TN == 2 || TN == 4, "WMMA GEMV N-tiles per block");
    constexpr int U = Exl3WmmaTnU<TN, M>::value;
    constexpr int MT = M == 8 ? 1 : M / 16;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;

    extern __shared__ char shared_mem[];
    half* sb = ((half*) shared_mem) + warp_id * TN * U * 256;
    float* sh_red = (float*) shared_mem;   // overlays the B slots, written only after a block barrier

    const int num_k_tiles = size_k / 16;
    const int chunk = (num_k_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    const int kb0 = warp_id * chunk;
    const int kb1 = kb0 + chunk < num_k_tiles ? kb0 + chunk : num_k_tiles;

    const int h = lane >> 4;
    const int r = lane & 15;
    // Rows past size_m read row 0: they only land in output rows the epilogue never stores
    uint32_t a_off[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
    {
        const int row = 16 * mt + r;
        a_off[mt] = (uint32_t) (((row < size_m ? row : 0) * size_k + 4 * h) * sizeof(half));
    }
    exl3_g_char* a_g = (exl3_g_char*) (const char*) exl3_uni_ptr(A);
    const int b_off = 32 * (r & 7) + 4 * (r >> 3) + 16 * h;

    constexpr int R = Exl3LanePlan<bits>::R;
    constexpr int tile_bytes = Exl3Width<bits>::tile_bytes;
    const Exl3LanePlan<bits> lp = exl3_lane_plan<bits>(lane);
    uint32_t off[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) off[i] = lp.off[i];
    const uint32_t b_stride = (uint32_t) exl3_uni(n_tiles) * tile_bytes;
    exl3_g_char* b_c = (exl3_g_char*) (const char*) exl3_uni_ptr(B)
                       + ((size_t) exl3_uni(kb0) * exl3_uni(n_tiles) + exl3_uni(tile_n0)) * tile_bytes;

    exl3_f8 cu[TN][MT][U];
    #pragma unroll
    for (int t = 0; t < TN; ++t)
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int u = 0; u < U; ++u) cu[t][mt][u] = exl3_f8{};
    int kt = exl3_uni(kb0);
    const int kend = exl3_uni(kb1);
    for (; kt + U <= kend; kt += U)
    {
        #pragma unroll
        for (int i = 0; i < R; ++i) exl3_opaque(off[i]);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) exl3_opaque(a_off[mt]);
        exl3_gemv_wmma_tn_batch<bits, cb, MT, TN, U, U>(b_c, b_stride, off, lp, a_g, a_off, kt, sb, lane, b_off, cu);
        b_c += (size_t) U * b_stride;
    }
    if constexpr (U > 1)
    {
        for (; kt < kend; ++kt)
        {
            exl3_gemv_wmma_tn_batch<bits, cb, MT, TN, U, 1>(b_c, b_stride, off, lp, a_g, a_off, kt, sb, lane, b_off, cu);
            b_c += b_stride;
        }
    }

    exl3_f8 c[TN][MT];
    #pragma unroll
    for (int t = 0; t < TN; ++t)
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
        {
            c[t][mt] = cu[t][mt][0];
            #pragma unroll
            for (int u = 1; u < U; ++u) c[t][mt] += cu[t][mt][u];
        }

    __syncthreads();   // every wave is done with its B slots before sh_red overlays them
    #pragma unroll
    for (int t = 0; t < TN; ++t)
    {
        // Lane (r, h) of M tile mt holds rows 16 mt + 8 h + i of column r; at M == 8 only h == 0 is real
        if (M > 8 || lane < 16)
        {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    sh_red[(warp_id * M + 16 * mt + 8 * h + i) * 16 + r] = c[t][mt][i];
        }
        __syncthreads();
        if (warp_id == 0)
        {
            float acc[M];
            #pragma unroll
            for (int i = 0; i < M; ++i)
            {
                float s = 0.0f;
                if (lane < 16)
                {
                    #pragma unroll
                    for (int w = 0; w < WARPS_PER_BLOCK; ++w) s += sh_red[(w * M + i) * 16 + lane];
                }
                acc[i] = s;
            }
            exl3_gemv_fused_epilogue_mr<c_fp32, M>
            (
                acc, Cb, row_off, ldc, size_m, tile_n0 + t, lane, svh, seg_counters + (tile_n0 + t) / 8
            );
        }
        __syncthreads();
    }
#else
    __builtin_trap();
#endif
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, int TN>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_wmma_tn_single
(
    Exl3GemvMrParams* __restrict__ pb,
    const int size_k,
    const int size_n,
    const int size_m
)
{
    exl3_gemv_wmma_tn_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M, TN>
    (
        pb->A_had, pb->B, size_n / 16, blockIdx.x * TN, size_k,
        pb->C, 0, size_n, size_m, pb->svh, pb->seg_counters
    );
}

// Multi-matrix form: blockIdx.y is the slot
template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M, int TN>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_wmma_tn_multi
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,
    void* const* __restrict__ c_list
)
{
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * TN;
    int orig_pos;
    const int mat_index = exl3_mgemv_mat_index(pb->indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0) return;   // block-uniform
    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    if (tile_n >= n_j / 16) return;   // block-uniform; widths are multiples of 128, so all TN tiles are in range
    exl3_gemv_wmma_tn_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M, TN>
    (
        A_had + (int64_t) j * size_m * size_k, (const uint16_t*) B_list[mat_index], n_j / 16, tile_n, size_k,
        c_list ? c_list[mat_index] : pb->Cm,
        c_list ? 0 : (int64_t) j * size_m * size_n,
        c_list ? n_j : size_n,
        size_m, (const half*) svh_list[mat_index], pb->seg_counters + j * (size_n / 128)
    );
}

template <int bits, bool c_fp32, int cb, int WARPS_PER_BLOCK, int M>
static __global__
__launch_bounds__(WARPS_PER_BLOCK * 32)
__attribute__((amdgpu_flat_work_group_size(WARPS_PER_BLOCK * 32, WARPS_PER_BLOCK * 32)))
void exl3_gemv_mr_dot_multi
(
    Exl3GemvMrParams* __restrict__ pb,
    const uintptr_t* __restrict__ B_list,
    const uintptr_t* __restrict__ svh_list,
    const half* __restrict__ A_had,
    const int size_k,
    const int size_n,
    const int size_m,
    const int bszm,
    const int min_index,
    const int max_index,
    const int* __restrict__ size_n_list,  // per-matrix widths; size_n is the max
    void* const* __restrict__ c_list,     // per-matrix output bases (m rows, stride n_j)
    const int core,
    const int tpb,
    const int num_tokens,                 // weighted form: reduction groups (0: unweighted)
    const int weighted
)
{
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int j = blockIdx.y;
    const int tile_n = blockIdx.x * tpb;
    const int n_tiles = size_n / 16;

    int orig_pos;
    int mat_index = exl3_mgemv_mat_index(pb->indices, j, bszm, min_index, max_index, &orig_pos);
    if (mat_index < 0)   // block-uniform
    {
        // Weighted form: a skipped slot (negative index, no packing) still has to arrive
        // at the grouped reduce, as an all-zero row -- adding +0 leaves every sum exactly
        // what skipping the row gives, which is the cooperative kernel's semantics
        if (M == 1 && weighted && min_index < 0 && warp_id == 0)
        {
            const int n_segs0 = size_n / 128;
            const int red_target = exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
            for (int t = 0; t < tpb; ++t)
                exl3_gemv_mr_zero_epilogue<c_fp32>
                (
                    pb->Cm, (int64_t) j * size_n, size_n, tile_n + t, lane,
                    pb->seg_counters + j * n_segs0 + (tile_n + t) / 8,
                    pb->red_counters + (tile_n + t) / 8, red_target, num_tokens
                );
        }
        return;
    }
    const int n_j = size_n_list ? size_n_list[mat_index] : size_n;
    const int n_tiles_j = n_j / 16;
    if (tile_n >= n_tiles_j) return;   // block-uniform

    void* Cb = c_list ? c_list[mat_index] : pb->Cm;
    const int64_t row_off = c_list ? 0 : (int64_t) j * size_m * size_n;
    const int ldc = c_list ? n_j : size_n;
    const int n_segs = size_n / 128;
    if (M == 1 && weighted)   // launch-uniform; size_m == 1, no lists (entry point)
    {
        const half* weights = pb->weights;
        const float w_scale = 0.088388347648f * __half2float(weights[orig_pos]);
        const int red_target = exl3_mgemv_packed_count(pb->indices, bszm, min_index, max_index);
        exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
        (
            A_had + (int64_t) j * size_m * size_k, size_k,
            (const uint16_t*) B_list[mat_index], size_k, n_tiles_j, tile_n,
            Cb, row_off, ldc, size_m, (const half*) svh_list[mat_index],
            pb->seg_counters + j * n_segs, warp_id, lane, core, tpb,
            w_scale, pb->red_counters, red_target, size_n, num_tokens
        );
        return;
    }
    exl3_gemv_mr_body<bits, c_fp32, cb, WARPS_PER_BLOCK, M>
    (
        A_had + (int64_t) j * size_m * size_k, size_k,
        (const uint16_t*) B_list[mat_index], size_k, n_tiles_j, tile_n,
        Cb, row_off, ldc, size_m, (const half*) svh_list[mat_index],
        pb->seg_counters + j * n_segs, warp_id, lane, core, tpb
    );
}
