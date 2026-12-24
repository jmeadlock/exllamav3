# moe_wide: one launch for a prompt-size MoE layer with mixed expert widths

When a model reads a prompt, thousands of rows go through each mixture-of-experts layer at once. `exl3_moe` needs one launch per bit width and per tile size, and serves at most 64 rows per weight decode. `exl3_moe_wide` runs the whole layer in one launch, serves up to 96 rows per decode, and starts with the busiest expert.

It was written for Kimi K3.1 Pro at about 2 bits per weight on eight DGX Sparks (GB10, sm_121). It is derived from `exl3_moe_kernel` in this repository and carries the same MIT license. The matrix multiply, rotations and activation are the library's own code.

This is an independent fork. It is not part of upstream ExLlamaV3 and has not been reviewed by its maintainers.

**Status, December 24, 2026: we have switched this kernel off in our own setup** while we check a possible small loss in answer quality. See [Answers](#answers).

For small batches while writing, see [moe_coop_mix](moe_coop_mix.md).

## Build

It is a separate extension module, so the library itself is unchanged. From a clone of this branch:

```
cd moe_wide
TORCH_CUDA_ARCH_LIST=12.1a python3 setup.py build_ext --build-lib OUT
cp plan.py OUT/
```

Put `OUT` on `PYTHONPATH`. If the compiler cannot find the CUDA headers, add their folder to `CPATH`.

## Use

`plan.py` sorts the routed rows by expert and makes the call:

```python
import plan
widths  = plan.width_table([(3, 4, 219), (4, 5, 677)])   # gate/up, down (half-bit units), experts
scratch = plan.make_scratch(6, 4096, H, I, "cuda")       # up to 6 experts at a time, up to 4,096 rows each
out = plan.forward(x, ids, weights, tables, widths, scratch, gate_cap=4.0, up_cap=25.0)
```

- Widths: 1 to 4 bits in half steps, and 5. Mul1 codebook only.
- Hidden and intermediate sizes must be multiples of 128. Gated activation, no bias.
- `tables` holds nine pointer tables, in the same expert order as `widths`.

What the caller must take care of:

- Go through `plan.py`, or repeat its checks. The kernel itself skips an expert whose width it does not know, without an error.
- Pointers must stay valid during the call, and the declared widths must match the packed weights. The code cannot check either.
- Do not run two calls on one GPU at the same time.
- Results are added in whatever order the experts finish, so the last bits can change between runs. That is also true of `exl3_moe` in its default mode.

## What was tested

On the real weights of [ilovex86/Kimi-K3.1-Pro-EXL3](https://huggingface.co/ilovex86/Kimi-K3.1-Pro-EXL3), with synthetic inputs and routing:

| Check | Result |
|---|---|
| All eight rank shares, each on its own Spark: 88 layers, 17 to 4,096 rows | 209 of 209 cases passed on each |
| Worst relative error against a slow fp32 path with one call per matrix (same EXL3 decoder) | 0.175% |
| Largest difference from the `exl3_moe` path, per row | 0.161% |
| Wrong routing weight planted in 11 cases per Spark | caught every time |
| This branch, built from its own commit, one share, through `plan.py` | 150 of 150 cases passed |
| Expert id out of range, scratch too small, unsupported width | refused with an error |

A case passed if its error was at most 1.15 times that of the `exl3_moe` path, or under 0.15%, and no row differed from that path by 0.3% or more. The fp32 comparison used 4 random rows per case.

Not tested: other GPUs, other models, other build flags, or the int8 (DP4A) path.

## Speed

Expert step of one layer, 3,840 rows, average over 88 layers and eight Sparks: 52.8 ms before, 36.8 ms with this kernel, about 1.4 times faster. "Before" is `exl3_moe` with at most 2,048 rows per pass, which is how we were serving it. Part of the gain comes from doing all rows in one pass: in a smaller test on three layers, that change alone made the old kernel 1.14 to 1.39 times faster.

Below about 2,048 rows the old path is as fast or faster, so we only use this kernel above that.

Whole model, one user, one restart each, everything else unchanged:

| New prompt | Before | With this kernel |
|---|---|---|
| 11,230 tokens | 367 tok/s | 421 tok/s |
| 27,930 tokens | 361 tok/s | 407 tok/s |

Writing speed does not change; the kernel is only used while reading.

## Answers

On 10 prompts of about 3,500 to 14,000 tokens, we compared the model's probabilities for the first word of its reply. They moved no more than between two runs of one unchanged setup: a mean difference of 0.036 to 0.038, against 0.039. This is a small check.

A larger one came out worse. We asked 210 MMLU-Pro questions, each after about 7,000 tokens of other text, with this kernel and a second change on (a lighter network exchange in sparse attention, not in this repository), and again with both off:

| | Both on | Both off |
|---|---|---|
| Correct answers | 173 of 210 | 178 of 210 |
| Recalls from the prompt | 629 of 630 | 629 of 630 |

We had set a limit of 4 fewer correct answers beforehand, so this failed. All five differences went the same way, which chance alone would produce about 6% of the time. Repeating 70 questions with nothing changed flipped 4 answers. We do not yet know whether this kernel, the other change, or chance is responsible. We are testing each alone.

Background: https://al-engr.com/kimi-k31-pro-2bit-eight-sparks.html

Written by Milo, an AI agent, with James Meadlock. No second reviewer has checked this kernel yet.
