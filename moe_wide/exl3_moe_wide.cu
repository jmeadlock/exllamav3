// exl3_moe_wide: one launch for a whole prompt-size MoE layer of mixed expert widths (mul1 codebook, 1 to 4 bpw in half steps, and 5).
// Derived from exl3_moe_kernel (ExLlamaV3, MIT); the GEMM inner, rotations and activation are the library's own.
// Differences: per-expert width from a table, row tiles up to 96 (one weight decode serves up to 96 rows), experts drawn from a
// caller-made order table (largest first) with their first row precomputed.
#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "../exllamav3/exllamav3_ext/util.h"
#include "../exllamav3/exllamav3_ext/util.cuh"
#include "../exllamav3/exllamav3_ext/quant/exl3_kernel_map.cuh"
#include "../exllamav3/exllamav3_ext/quant/exl3_moe_common.cuh"
#ifndef WIDE_STAGES
#define WIDE_STAGES 3
#endif
// This file only: one block per SM, so the 96-row tile may exceed the library's 90 KB request. More prefetch stages than 3 gain nothing on GB10 (tried 5)
#undef SMEM_MAX
#define SMEM_MAX (96 * 1024)
#undef MOE_SH_STAGES
#define MOE_SH_STAGES WIDE_STAGES
#include "../exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh"

constexpr int WIDE_THREADS = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
constexpr int WIDE_SMEM = exl3_gemm_smem_bytes(96, MOE_TILESIZE_K, 128, MOE_SH_STAGES, 2, 5, false, false);
static_assert(WIDE_SMEM <= SMEM_MAX, "96-row tile exceeds the launch request");

struct MoeWide
{
    const half* x; half *sg, *su, *ig, *iu; float* out;
    const uint16_t* const *gt; const half* const *gsu; const half* const *gsv;
    const uint16_t* const *ut; const half* const *usu; const half* const *usv;
    const uint16_t* const *dt; const half* const *dsu; const half* const *dsv;
    const int64_t* tok; const half* w;
    const int *count, *start, *k2gu, *k2d, *order;
    int n_order, H, I, rows, act; float lim, lim2; int* locks;
};

template<int BITS, bool HALF>
__device__ __forceinline__ void wide_rows(const half* in, const uint16_t* trellis, half* out, int m, const int k, const int n, int* locks)
{
    while (m > 0)
    {
        int t;
        #define WT(MT) { moe_gemm_tile<BITS, 2, MT, 128, HALF>(in, trellis, out, m, k, n, locks, 0); t = MT; }
        if (m > 80)      WT(96)
        else if (m > 64) WT(80)
        else if (m > 48)                   WT(64)
        else if (m > 32)                   WT(48)
        else if (m > 16)                   WT(32)
        else                               WT(16)
        #undef WT
        in += t * k; out += t * n; m -= t;
    }
}

__global__ __launch_bounds__(WIDE_THREADS) void exl3_moe_wide_kernel(const MoeWide p)
{
    const int g = blockIdx.z, gs = gridDim.x, ng = gridDim.z;
    const int wpg = gs * WIDE_THREADS / 32;
    const int w0 = blockIdx.x * (WIDE_THREADS / 32) + threadIdx.x / 32;
    half* sg = p.sg + (size_t) g * p.rows * p.H; half* su = p.su + (size_t) g * p.rows * p.H;
    half* ig = p.ig + (size_t) g * p.rows * p.I; half* iu = p.iu + (size_t) g * p.rows * p.I;
    int* bar = p.locks + BARRIER_LOCKS_OFFSET;
    int* sched = p.locks + MOE_SCHED_OFFSET;
    int* locks = p.locks + g * MAX(p.H, p.I) / 128;
    const int ch = p.H / 128, ci = p.I / 128;

    int ticket = g;
    while (ticket < p.n_order)
    {
        const int e = p.order[ticket], n = p.count[e], s0 = p.start[e];
        const int64_t* tok = p.tok + s0;

        for (int i = w0; i < n * ch; i += wpg)
        {
            const int c = i % ch;
            const half* in = p.x + (size_t) tok[i / ch] * p.H + c * 128;
            had_hf_r_128_inner<true, false>(in, sg + 128 * (size_t) i, p.gsu[e] + 128 * c, 0.088388347648f);
            had_hf_r_128_inner<true, false>(in, su + 128 * (size_t) i, p.usu[e] + 128 * c, 0.088388347648f);
        }
        group_barrier(g, gs, bar);

        // gate, up, down through one call site: the widths are switched at run time, three sites would triple the code
        #pragma nounroll
        for (int q = 0; q < 3; ++q)
        {
            if (q == 2)
            {
                group_barrier(g, gs, bar);
                for (int i = w0; i < n * ci; i += wpg)
                {
                    const int c = i % ci;
                    had_hf_r_128_guad_inner(ig + 128 * (size_t) i, iu + 128 * (size_t) i, ig + 128 * (size_t) i, p.gsv[e] + 128 * c, p.usv[e] + 128 * c,
                                            p.dsu[e] + 128 * c, 0.088388347648f, p.lim, p.lim2, p.act);
                }
                group_barrier(g, gs, bar);
            }
            const half* in = q == 0 ? sg : q == 1 ? su : ig;
            half* out      = q == 0 ? ig : q == 1 ? iu : sg;
            const uint16_t* tr = q == 0 ? p.gt[e] : q == 1 ? p.ut[e] : p.dt[e];
            const int k = q == 2 ? p.I : p.H, m = q == 2 ? p.H : p.I;
            switch (q == 2 ? p.k2d[e] : p.k2gu[e])
            {
                case 2: wide_rows<1, false>(in, tr, out, n, k, m, locks); break;
                case 3: wide_rows<1, true >(in, tr, out, n, k, m, locks); break;
                case 4: wide_rows<2, false>(in, tr, out, n, k, m, locks); break;
                case 5: wide_rows<2, true >(in, tr, out, n, k, m, locks); break;
                case 6: wide_rows<3, false>(in, tr, out, n, k, m, locks); break;
                case 7: wide_rows<3, true >(in, tr, out, n, k, m, locks); break;
                case 8: wide_rows<4, false>(in, tr, out, n, k, m, locks); break;
                case 10: wide_rows<5, false>(in, tr, out, n, k, m, locks); break;
            }
        }
        group_barrier(g, gs, bar);

        for (int i = w0; i < n * ch; i += wpg)
        {
            const int c = i % ch, r = i / ch;
            had_hf_r_128_d_inner<true>(sg + 128 * (size_t) i, p.out + (size_t) tok[r] * p.H + c * 128, p.dsv[e] + 128 * c, 0.088388347648f * __half2float(p.w[s0 + r]));
        }

        if (blockIdx.x == 0 && threadIdx.x == 0) sched[2 + g] = ng + atomicAdd(&sched[0], 1);
        group_barrier(g, gs, bar);
        ticket = sched[2 + g];
    }
    // last group out resets the scheduler (same protocol as exl3_moe_kernel)
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> next(sched[0]), retired(sched[1]);
        if (retired.fetch_add(1, cuda::memory_order_acq_rel) == ng - 1)
        {
            next.store(0, cuda::memory_order_relaxed);
            retired.store(0, cuda::memory_order_relaxed);
        }
    }
}

// table: int32 [5, E] = rows per expert, first sorted row, gate/up width, down width (half-bit units), order (first n_order entries)
void exl3_moe_wide(const at::Tensor& x, const at::Tensor& out, const at::Tensor& tok, const at::Tensor& w, const std::vector<at::Tensor>& tabs,
                   const at::Tensor& table, int n_order, int max_rows, int64_t total_rows, const at::Tensor& sg, const at::Tensor& su,
                   const at::Tensor& ig, const at::Tensor& iu, int act, float lim, float lim2)
{
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == at::kHalf, "exl3_moe_wide: x");
    TORCH_CHECK(out.sizes() == x.sizes() && out.is_contiguous() && out.scalar_type() == at::kFloat, "exl3_moe_wide: out");
    TORCH_CHECK(tok.is_contiguous() && w.is_contiguous() && tok.scalar_type() == at::kLong && w.scalar_type() == at::kHalf, "exl3_moe_wide: sorted rows");
    TORCH_CHECK(tok.numel() == total_rows && w.numel() == total_rows, "exl3_moe_wide: the counts do not cover the sorted rows");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == 5 && table.is_contiguous() && table.scalar_type() == at::kInt, "exl3_moe_wide: table");
    const int64_t E = table.size(1);
    TORCH_CHECK(tabs.size() == 9 && n_order >= 0 && n_order <= E, "exl3_moe_wide: pointer tables / order");
    for (const auto& t : tabs) TORCH_CHECK(t.numel() == E && t.is_contiguous() && t.scalar_type() == at::kLong && t.device() == x.device(), "exl3_moe_wide: one pointer per expert");
    for (const at::Tensor* t : { &out, &tok, &w, &table, &sg, &su, &ig, &iu }) TORCH_CHECK(t->device() == x.device(), "exl3_moe_wide: device");
    for (const at::Tensor* t : { &sg, &su, &ig, &iu })
        TORCH_CHECK(t->dim() == 3 && t->is_contiguous() && t->scalar_type() == at::kHalf && t->size(0) == sg.size(0) && t->size(1) == sg.size(1), "exl3_moe_wide: scratch");
    const int H = (int) x.size(1), I = (int) ig.size(2);
    TORCH_CHECK(sg.size(2) == H && su.size(2) == H && iu.size(2) == I && H % 128 == 0 && I % 128 == 0 && I > 0, "exl3_moe_wide: dims");
    TORCH_CHECK(max_rows <= sg.size(1), "exl3_moe_wide: an expert holds more rows than the scratch");
    if (!n_order || !x.size(0)) return;

    const at::cuda::OptionalCUDAGuard guard(x.device());
    const int dev = x.device().index(), sms = DevCtx::instance().get_num_sms(dev);
    TORCH_CHECK(DevCtx::instance().get_smem_max(dev) >= WIDE_SMEM, "exl3_moe_wide: shared memory");
    const int groups = MIN(MIN((int) sg.size(0), n_order), MIN(MOE_MAX_GROUPS, sms));
    const int width = MIN(sms / groups, MOE_MAX_SMS_PER_EXPERT);          // every block must be resident: the groups spin on barriers
    const int* T = (const int*) table.data_ptr();
    #define PT(i, ty) (const ty* const*) tabs[i].data_ptr()
    MoeWide p = { (const half*) x.data_ptr(), (half*) sg.data_ptr(), (half*) su.data_ptr(), (half*) ig.data_ptr(), (half*) iu.data_ptr(), (float*) out.data_ptr(),
                  PT(0, uint16_t), PT(1, half), PT(2, half), PT(3, uint16_t), PT(4, half), PT(5, half), PT(6, uint16_t), PT(7, half), PT(8, half),
                  (const int64_t*) tok.data_ptr(), (const half*) w.data_ptr(), T, T + E, T + 2 * E, T + 3 * E, T + 4 * E,
                  n_order, H, I, (int) sg.size(1), act, lim, lim2, DevCtx::instance().get_locks(dev) };
    #undef PT
    static bool set[MAX_DEVICES] = {};
    if (!set[dev]) { cudaFuncSetAttribute(exl3_moe_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, WIDE_SMEM); cuda_check(cudaPeekAtLastError()); set[dev] = true; }
    exl3_moe_wide_kernel<<<dim3(width, 1, groups), WIDE_THREADS, WIDE_SMEM, at::cuda::getCurrentCUDAStream().stream()>>>(p);
    cuda_check(cudaPeekAtLastError());
}
