#pragma once

#include "exl3_moe_coop.cuh"
#include <vector>

// One launch pair (gate/up, down) for a MoE layer whose experts have different bit widths. Every block looks up the
// width of its own expert; the tile, the run table and the counters are those of exl3_moe_coop, and the slots are summed
// in the order of one exl3_moe_coop launch per width group followed by adding the group outputs in group order.
//
// The caller owns the scratch: ctr must be zero before the first call, and calls that share scratch must run in order on
// one stream. The pointer tables hold raw device addresses; the weights must outlive the call (or the captured graph) and
// match the declared widths. Neither can be checked here.

#define MOE_COOP_MIX_GROUPS 8

struct MoeCoopMix
{
    int n;                              // width groups; group g holds local experts [hi[g - 1], hi[g])
    int hi[MOE_COOP_MIX_GROUPS];
    int k2_gu[MOE_COOP_MIX_GROUPS];     // half-bit units: 2 * bits + half
    int k2_d[MOE_COOP_MIX_GROUPS];
};

// mul1 codebook, gated, no bias, no shared expert, every routed expert local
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
);
