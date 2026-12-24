// Mixed-width fused MoE launch, see exl3_moe_coop_mix.cuh. The kernels follow exl3_moe_coop_{a,b}_kernel<WIDE = true>;
// the differences are the width lookup per block and the per-group sum in the down epilogue

#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "../util.h"
#include "../util.cuh"
#include "exl3_devctx.cuh"
#include "bits_k.cuh"
#include "exl3_moe_coop_mix.cuh"
#include "exl3_moe_coop_kernel.cuh"

namespace exl3_moe_coop_ns {

constexpr int MIX_THREADS = tile_threads<true>();
constexpr int MIX_WARPS = tile_warps<true>();
constexpr int MIX_COLS = tile_cols<true>();
constexpr int MIX_TOPK = 16;
static_assert(MIX_COLS == 128 && tile_gpc<true>() == 1, "expected one 128-column chunk per block");
static_assert(MIX_TOPK * 128 * 4 <= smem_red_bytes(), "slot staging exceeds sh_red");

__device__ __forceinline__ int mix_group(const MoeCoopMix& m, int local)
{
    int g = 0;
    #pragma unroll
    for (int j = 0; j < MOE_COOP_MIX_GROUPS - 1; ++j)
        g += (j < m.n - 1 && local >= m.hi[j]) ? 1 : 0;
    return g;
}

__device__ __forceinline__ void gemv_tile_k2
(
    int k2, const uint32_t* B32, const half2* A2, size_t a_stride2, const int* rows, int nrows,
    void* C, size_t c_stride, bool c_f32, int kslices, int ntiles, int group, float* sh_red
)
{
    #define MIX_TILE(BITS, HALF) \
        gemv_tile<BITS, 2, true, HALF>(B32, A2, a_stride2, rows, nrows, C, c_stride, c_f32, 0, kslices, ntiles, group, sh_red); break;
    switch (k2)
    {
        case 2:  MIX_TILE(1, false)
        case 3:  MIX_TILE(1, true)
        case 4:  MIX_TILE(2, false)
        case 5:  MIX_TILE(2, true)
        case 6:  MIX_TILE(3, false)
        case 7:  MIX_TILE(3, true)
        case 8:  MIX_TILE(4, false)
        case 10: MIX_TILE(5, false)
        default: break;                 // refused by the launcher
    }
    #undef MIX_TILE
}

// Same as exl3_moe_coop_rot_kernel, which is private to its translation unit
__global__ __launch_bounds__(THREADS)
void exl3_moe_coop_mix_rot_kernel(const MoeCoopParams p)
{
    __shared__ int16_t sh_order[MAX_SLOTS];
    __shared__ int16_t sh_local[MAX_SLOTS];
    __shared__ int sh_scan[WK];
    __shared__ int sh_res[4];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int chunks = p.Hi / 128;
    if (blockIdx.x == 0) build_runs(p, sh_order, sh_local, sh_scan, sh_res);
    const int item = blockIdx.x * (THREADS / 32) + warp;
    if (item >= p.bsz * p.topk * chunks * 2) return;
    const int s = item / (chunks * 2);
    const int rem = item % (chunks * 2);
    const bool is_gate = (rem % 2) == 0;
    const SlotInfo si = slot_info(p, s);
    if (!si.active) return;
    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[si.local];
    half* dst = (is_gate ? p.had_g : p.had_u) + (size_t) s * p.Hi;
    rotate_chunk(p, si.row, suh, rem / 2, dst, lane);
}

__global__ __launch_bounds__(MIX_THREADS)
void exl3_moe_coop_mix_a_kernel(const MoeCoopParams p, const MoeCoopMix m)
{
    extern __shared__ uint32_t smem_dyn[];
    half* sh_A = p.a_global ? nullptr : (half*) smem_dyn;
    float* sh_red = (float*) (smem_dyn + (p.a_global ? 0 : p.Hi / 2));
    __shared__ int sh_last[ROWS];
    __shared__ int sh_res[4];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int ng = p.I / MIX_COLS;

    // Reset the down stage's counters for this call
    for (int i = blockIdx.x * MIX_THREADS + threadIdx.x; i < p.ctr_b_len; i += gridDim.x * MIX_THREADS)
        p.ctr_b[i] = 0;

    const bool is_gate = (blockIdx.x % 2) == 0;
    const int rem = blockIdx.x / 2;
    const int run_idx = rem / ng;
    const int chunk = rem % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows, sh_res)) return;
    const int local = slot_info(p, sh_rows[0]).local;

    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const half2* A2;
    size_t a_stride2;
    if (p.a_global)
    {
        A2 = (const half2*) (is_gate ? p.had_g : p.had_u);
        a_stride2 = (size_t) p.Hi / 2;
    }
    else
    {
        const SlotInfo si = slot_info(p, sh_rows[0]);
        for (int c = warp; c < p.Hi / 128; c += MIX_WARPS)
            rotate_chunk(p, si.row, suh, c, sh_A, lane);
        __syncthreads();
        A2 = (const half2*) sh_A;
        a_stride2 = 0;
    }

    gemv_tile_k2(m.k2_gu[mix_group(m, local)], (const uint32_t*) (is_gate ? p.g_trellis : p.u_trellis)[local], A2, a_stride2,
                 sh_rows, nrows, is_gate ? p.gu_g : p.gu_u, p.I, p.gu_f32, p.Hi / 16, p.I / 16, chunk, sh_red);

    __threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
        sh_last[threadIdx.x] = (atomicAdd(p.ctr_a + (size_t) sh_rows[threadIdx.x] * (p.I / 128) + chunk, 1) == 1) ? 1 : 0;
    __syncthreads();
    if (warp < nrows && sh_last[warp])
    {
        __threadfence();
        const int col = chunk * 128 + lane * 4;
        const size_t off = (size_t) sh_rows[warp] * p.I + col;
        auto load = [&] (const void* buf, float& v0, float& v1, float& v2, float& v3)
        {
            if (p.gu_f32) load_f4_cg(((const float*) buf) + off, v0, v1, v2, v3);
            else          load_h4_cg(((const half*) buf) + off, v0, v1, v2, v3);
        };
        float u0, u1, u2, u3, g0, g1, g2, g3;
        load(p.gu_u, u0, u1, u2, u3);
        had128(u0, u1, u2, u3, lane);
        scale_h4(((const half*) p.u_svh[local]) + col, u0, u1, u2, u3);
        load(p.gu_g, g0, g1, g2, g3);
        had128(g0, g1, g2, g3, lane);
        scale_h4(((const half*) p.g_svh[local]) + col, g0, g1, g2, g3);

        float a0 = act_gate(p.act, true, g0, u0, p.act_limit, p.act_limit2);
        float a1 = act_gate(p.act, true, g1, u1, p.act_limit, p.act_limit2);
        float a2 = act_gate(p.act, true, g2, u2, p.act_limit, p.act_limit2);
        float a3 = act_gate(p.act, true, g3, u3, p.act_limit, p.act_limit2);

        scale_h4(((const half*) p.d_suh[local]) + col, a0, a1, a2, a3);
        had128(a0, a1, a2, a3, lane);
        store_h4(p.act_out + off, a0, a1, a2, a3);
    }
}

__global__ __launch_bounds__(MIX_THREADS)
void exl3_moe_coop_mix_b_kernel(const MoeCoopParams p, const MoeCoopMix m)
{
    extern __shared__ uint32_t smem_dyn[];
    float* sh_red = (float*) smem_dyn;
    float* sh_slot = (float*) smem_dyn;             // [MIX_TOPK][128], used after gemv_tile
    __shared__ int sh_last[ROWS];
    __shared__ int sh_res[4];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int ng = p.Ho / MIX_COLS;

    // Reset the gate/up stage's counters for the next call
    for (int i = blockIdx.x * MIX_THREADS + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * MIX_THREADS)
        p.ctr_a[i] = 0;

    write_empty_rows_grid(p, MIX_WARPS, warp, lane);

    const int run_idx = blockIdx.x / ng;
    const int chunk = blockIdx.x % ng;
    int nrows = 0;
    if (!read_run(p, run_idx, sh_rows, nrows, sh_res)) return;
    const int local = slot_info(p, sh_rows[0]).local;

    gemv_tile_k2(m.k2_d[mix_group(m, local)], (const uint32_t*) p.d_trellis[local], (const half2*) p.act_out, (size_t) p.I / 2,
                 sh_rows, nrows, p.d_out, p.Ho, true, p.I / 16, p.Ho / 16, chunk, sh_red);

    __threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int row = sh_rows[threadIdx.x] / p.topk;
        int n = 0;
        for (int k = 0; k < p.topk; ++k)
            n += slot_info(p, row * p.topk + k).active ? 1 : 0;
        sh_last[threadIdx.x] = (atomicAdd(p.ctr_b + (size_t) row * (p.Ho / 128) + chunk, 1) == n - 1) ? 1 : 0;
    }
    __syncthreads();
    int any_last = 0;
    for (int r = 0; r < nrows; ++r) any_last |= sh_last[r];
    if (!any_last) return;
    __threadfence();

    const int col = chunk * 128 + lane * 4;
    for (int r = 0; r < nrows; ++r)
    {
        if (!sh_last[r]) continue;
        const int row = sh_rows[r] / p.topk;

        for (int k = warp; k < p.topk; k += MIX_WARPS)
        {
            const int sk = row * p.topk + k;
            const SlotInfo sj = slot_info(p, sk);
            if (!sj.active) continue;
            float v0, v1, v2, v3;
            load_f4_cg(p.d_out + (size_t) sk * p.Ho + col, v0, v1, v2, v3);
            had128(v0, v1, v2, v3, lane);
            scale_h4(((const half*) p.d_svh[sj.local]) + col, v0, v1, v2, v3);
            float* q = sh_slot + k * 128 + lane * 4;
            q[0] = v0; q[1] = v1; q[2] = v2; q[3] = v3;
        }
        __syncthreads();
        if (warp == 0)
        {
            // Per-group launches sum slots (w, w + WARPS) per warp, then the warps, then the groups. Same order here
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int g = 0; g < m.n; ++g)
            {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                for (int w = 0; w < MIX_WARPS; ++w)
                {
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    for (int k = w; k < p.topk; k += MIX_WARPS)
                    {
                        const SlotInfo sj = slot_info(p, row * p.topk + k);
                        if (!sj.active || mix_group(m, sj.local) != g) continue;
                        const float* q = sh_slot + k * 128 + lane * 4;
                        c0 += sj.w * q[0];
                        c1 += sj.w * q[1];
                        c2 += sj.w * q[2];
                        c3 += sj.w * q[3];
                    }
                    t0 += c0; t1 += c1; t2 += c2; t3 += c3;
                }
                o0 += t0; o1 += t1; o2 += t2; o3 += t3;
            }
            float* dst = p.out + (size_t) row * p.out_stride + col;
            if (col + 3 < p.H_out)
                *((float4*) dst) = make_float4(o0, o1, o2, o3);
            else
            {
                if (col + 0 < p.H_out) dst[0] = o0;
                if (col + 1 < p.H_out) dst[1] = o1;
                if (col + 2 < p.H_out) dst[2] = o2;
            }
        }
        __syncthreads();
    }
}

}  // namespace exl3_moe_coop_ns

void exl3_moe_coop_mix
(
    const at::Tensor& x,
    const at::Tensor& sel,
    const at::Tensor& rw,
    int Hi,
    const at::Tensor& g_trellis, const at::Tensor& g_suh, const at::Tensor& g_svh,
    const at::Tensor& u_trellis, const at::Tensor& u_suh, const at::Tensor& u_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    const std::vector<int>& hi,
    const std::vector<float>& K_gu,
    const std::vector<float>& K_d,
    int act,
    float act_limit,
    float act_limit2,
    at::Tensor& had_g,
    at::Tensor& had_u,
    at::Tensor& gu_g,
    at::Tensor& gu_u,
    at::Tensor& act_out,
    at::Tensor& d_out,
    at::Tensor& ctr,
    at::Tensor& out
)
{
    using namespace exl3_moe_coop_ns;
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(sel, kLong);
    TORCH_CHECK_DTYPE(rw, kHalf);
    TORCH_CHECK(sel.is_contiguous() && rw.is_contiguous(), "exl3_moe_coop_mix: sel/rw must be contiguous");
    TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "exl3_moe_coop_mix: x must be (bsz, H) with unit column stride");
    TORCH_CHECK(sel.sizes() == rw.sizes() && sel.dim() == 2 && sel.size(0) == x.size(0), "exl3_moe_coop_mix: sel/rw must be (bsz, topk)");

    MoeCoopMix m = {};
    m.n = (int) hi.size();
    TORCH_CHECK(m.n >= 1 && m.n <= MOE_COOP_MIX_GROUPS && (int) K_gu.size() == m.n && (int) K_d.size() == m.n,
                "exl3_moe_coop_mix: 1..", MOE_COOP_MIX_GROUPS, " width groups");
    for (int g = 0; g < m.n; ++g)
    {
        TORCH_CHECK(hi[g] > (g ? hi[g - 1] : 0), "exl3_moe_coop_mix: group bounds must increase");
        m.hi[g] = hi[g];
        m.k2_gu[g] = k2_from_K(K_gu[g]);
        m.k2_d[g] = k2_from_K(K_d[g]);
        for (int k2 : { m.k2_gu[g], m.k2_d[g] })
            TORCH_CHECK(k2 <= 8 || k2 == 10, "exl3_moe_coop_mix: widths are 1 to 4 in half steps, and 5");
    }

    // The kernels dereference these addresses, so refuse anything that does not describe one bank of n_local experts
    const int64_t n_experts = hi.back();
    for (const at::Tensor* t : { &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh, &d_trellis, &d_suh, &d_svh })
        TORCH_CHECK(t->dim() == 1 && t->numel() == n_experts, "exl3_moe_coop_mix: every pointer table needs one entry per expert");
    for (const at::Tensor* t : { &sel, &rw, &g_trellis, &g_suh, &g_svh, &u_trellis, &u_suh, &u_svh, &d_trellis, &d_suh, &d_svh,
                                 (const at::Tensor*) &had_g, (const at::Tensor*) &had_u, (const at::Tensor*) &gu_g, (const at::Tensor*) &gu_u,
                                 (const at::Tensor*) &act_out, (const at::Tensor*) &d_out, (const at::Tensor*) &ctr, (const at::Tensor*) &out })
        TORCH_CHECK(t->is_cuda() && t->device() == x.device(), "exl3_moe_coop_mix: all tensors must be on the device of x");
    TORCH_CHECK(x.is_cuda(), "exl3_moe_coop_mix: x must be a CUDA tensor");
    // x is read as half4, out is written as float4
    TORCH_CHECK((uintptr_t) x.data_ptr() % 8 == 0 && x.stride(0) % 4 == 0 && x.stride(0) >= x.size(1), "exl3_moe_coop_mix: x alignment or row stride");
    TORCH_CHECK(out.dim() == 2 && (uintptr_t) out.data_ptr() % 16 == 0 && out.stride(0) % 4 == 0 && out.stride(0) >= out.size(1),
                "exl3_moe_coop_mix: out must be (rows, H) with aligned, non-overlapping rows");
    TORCH_CHECK(act_limit > 0.0f && act_limit2 > 0.0f, "exl3_moe_coop_mix: activation limits must be positive");

    float kgu, kd; int cb;
    const c10::optional<at::Tensor> none = c10::nullopt;
    MoeCoopParams p = exl3_moe_coop_prepare(Hi, g_trellis, g_suh, g_svh, u_trellis, u_suh, u_svh, d_trellis, d_suh, d_svh,
                                            none, none, none, 2.0f, 2.0f, 2.0f, false, true, act, act_limit, act_limit2, true,
                                            had_g, had_u, gu_g, gu_u, act_out, d_out, ctr, out, none, kgu, kd, cb);
    TORCH_CHECK(m.hi[m.n - 1] == p.n_local && p.n_local < 32768, "exl3_moe_coop_mix: groups must cover the pointer tables");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int sms = DevCtx::instance().get_num_sms(x.device().index());
    p.x = (const half*) x.data_ptr();
    p.x_stride = (int) x.stride(0);
    p.bsz = (int) x.size(0);
    p.H = (int) x.size(1);
    p.topk = (int) sel.size(1);
    p.sel = (const int64_t*) sel.data_ptr();
    p.rw = (const half*) rw.data_ptr();
    // Same range rule as exl3_moe_coop: an id outside the bank contributes nothing and is never used as an index
    p.min_expert = 0;
    p.max_expert = p.n_local;
    p.a_global = p.bsz > 1;
    p.ksplit_a = 1;
    p.ksplit_b = 1;
    const int slots = p.bsz * p.topk;
    TORCH_CHECK(p.H % 4 == 0 && p.H <= p.Hi, "exl3_moe_coop_mix: H/Hi shape");
    TORCH_CHECK(p.topk >= 1 && p.topk <= MIX_TOPK && slots >= 1 && slots <= p.slots_max && p.bsz <= p.rows_max,
                "exl3_moe_coop_mix: batch exceeds the scratch");

    // exl3_moe_coop_launch picks the wide tile without a k split for these shapes; anything else would not be bit-identical
    const int grid_a = slots * 2 * (p.I / MIX_COLS);
    const int grid_b = slots * (p.Ho / MIX_COLS);
    TORCH_CHECK(grid_a >= 2 * sms && grid_b >= 2 * sms, "exl3_moe_coop_mix: layer too small for the wide tile");

    if (p.a_global)
    {
        exl3_moe_coop_mix_rot_kernel<<<CEIL_DIVIDE(slots * (p.Hi / 128) * 2, THREADS / 32), THREADS, 0, stream>>>(p);
        cuda_check(cudaPeekAtLastError());
    }
    exl3_moe_coop_mix_a_kernel<<<grid_a, MIX_THREADS, smem_a_bytes<8>(p.a_global ? 0 : p.Hi), stream>>>(p, m);
    cuda_check(cudaPeekAtLastError());
    exl3_moe_coop_mix_b_kernel<<<grid_b, MIX_THREADS, smem_b_bytes<8>(), stream>>>(p, m);
    cuda_check(cudaPeekAtLastError());
}
