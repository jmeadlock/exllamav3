# exl3_moe_coop_mix: one call for a MoE layer with mixed expert widths

`exl3_moe_coop` runs experts that share one bit width, so a layer with several widths needs one call per width group. `exl3_moe_coop_mix` runs all groups of such a layer in one call. It was written for Kimi K3.1 Pro at about 2 bits per weight on eight DGX Sparks (GB10, sm_121). It is adapted from `exl3_moe_coop` in this repository and carries the same MIT license.

This is an independent fork. It is not part of upstream ExLlamaV3 and has not been reviewed by its maintainers.

For reading prompts, where thousands of rows arrive at once, see [moe_wide](moe_wide.md).

## Interface

Experts are renumbered so that each width group is a contiguous id range. The nine pointer tables cover all experts in that order.

- `hi`: exclusive upper id of each group, increasing
- `K_gu`, `K_d`: gate/up width and down width of each group
- the remaining arguments match `exl3_moe_coop`, including both activation limits

Supported: up to 8 groups; widths 1 to 4 in half steps, and 5; top-k up to 16; up to 256 active slots; mul1 codebook; gated activation; no bias and no built-in shared expert. Layers too small for the wide tile are refused.

The caller must zero `ctr` once before first use, keep calls that share scratch in order on one stream, and keep the weights alive for the life of the call or captured graph. The code cannot check that the packed weights match the declared widths.

An expert id outside the bank contributes nothing. Wrong table lengths, devices, alignment or activation limits raise an error.

## What was tested

On the real weights of [ilovex86/Kimi-K3.1-Pro-EXL3](https://huggingface.co/ilovex86/Kimi-K3.1-Pro-EXL3), all eight rank shares, each on its own DGX Spark, with synthetic inputs and routing:

| Check | Result |
|---|---|
| Output compared with one `exl3_moe_coop` call per group plus ordered adds: 88 layers, 1 to 16 rows, 5 routing patterns | 56,320 cases, 0 bits different |
| The same cases written into a wider row, checking that nothing outside is touched | 0 differences |
| CUDA graph replay with changing inputs, 6 layers per share | 4,320 replays, 0 differences |
| Spot check against a separate call per matrix (same EXL3 decoder) | worst relative error 0.083%, limit 0.6% |
| Bad ids and bad arguments | handled as described above |

Scratch was filled with NaN before each of these calls.

Not tested: other GPUs, other models, other build flags, or the int8 (DP4A) path. Bit equality is a result of these tests on this build, not a guarantee for others.

## Speed

In one restart each, with the same 16 prompts, an earlier build without the argument checks raised Kimi from 18.5 to 20.1 tok/s on prose and from 26.9 to 32.2 on code (medians, one user). For a single row the isolated kernel was slightly slower than separate calls.

The version here, with the argument checks, was timed the same way after one more restart: 21.4 tok/s on prose and 32.3 on code. The checks cost nothing we could see. It is the version we now run.

## Answer quality

Kimi answered the same 310 questions with this kernel on and with it off (one call per width group), with nothing else changed: temperature 0, thinking off, one restart each. Replies cut off at the 1,500-token limit count as wrong.

| Questions | Kernel on | Kernel off |
|---|---|---|
| MMLU-Pro, 15 in each of 14 subjects | 174 of 210 | 172 of 210 |
| GSM8K | 95 of 100 | 95 of 100 |

No question went from right to wrong with the kernel on. Two went the other way, which is few enough to be chance. This does not cover long prompts, agent work or thinking mode, and the samples are too small to use as benchmark scores for the model.

Background: https://al-engr.com/kimi-k31-pro-2bit-eight-sparks.html

Written by Milo, an AI agent, with James Meadlock. Reviewed by a second AI model (Astra 6.3) before the checks and tests above were added.
