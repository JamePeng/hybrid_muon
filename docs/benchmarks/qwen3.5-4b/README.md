# Qwen3.5-4B single-step sensitivity

**Keep the default routing for a baseline.** The [watch example](../../../examples/qwen3.5-4b-watch.json) separates three output matrices for inspection while retaining their Muon settings.

## What changed after one update?

For each of 64 text decoder output projections, apply a virtual update to that matrix alone and compare the next-token distribution with the original model. KL divergence measures how far predictions moved. A negative change in validation negative log-likelihood (ΔNLL) means that the model assigned higher probability to the observed tokens on average.

| Projection (zero-based) | Observation | What to check in a longer run |
| --- | --- | --- |
| `31.mlp.down_proj` | Largest KL at all eight settings. Raising AdamW from `5e-5` to `1e-4` raised KL from 0.00314 to 0.01257 while the NLL improvement fell from 0.00370 to 0.00120. | Check whether larger steps still improve loss and how often continuations repeat. |
| `0.linear_attn.out_proj` | Second-largest KL for Muon. AdamW at `1.5e-5` increased mean NLL by 0.000171. Matched Muon reduced it by 0.000038. Both paired 95% intervals included zero. | Repeat across batches before changing the optimizer. |
| `31.self_attn.o_proj` | Second-largest KL for AdamW. At `1.5e-5`, validation NLL still fell by 0.001975. | Compare loss and generation quality alongside KL. |

![Prediction KL and validation loss changes for attention and MLP outputs in all 32 blocks](virtual.png)

At equal weight update norms, Muon moved predictions less at all 64 sites. AdamW achieved lower NLL at 62. The exceptions were the linear-attention outputs in blocks 0 and 1. The median final hidden-state change was 0.1152% for matched Muon and 0.2221% for AdamW. Smaller perturbations alone did not predict a better training outcome.

## Experimental setup

- Use the original Qwen3.5-4B text backbone. Compute the mean gradient over eight SFT prefixes. Score 16 different prefixes. Each input contains 128 tokens with 32 assistant-side targets, including possible reasoning tokens. The clean validation NLL was about 1.611395 over 512 targets.
- Start every intervention with empty optimizer state, no clipping and no weight decay. Use AdamW with betas `(0.9, 0.95)` and epsilon `1e-8`, or native Muon with momentum `0.95` and five Newton–Schulz iterations. The optimizer examples retain their normal weight decay settings for training.
- The [512 measurements](uniform-matrix-results.csv) cover 32 attention outputs and 32 MLP down projections. In the CSV, A and M denote AdamW and Muon. Multiply the numeric suffix by `1e-6` for the learning rate. `Mmatch` matches each matrix's Frobenius update norm to AdamW `1.5e-5`. Its rates ranged from `1.72e-3` to `5.82e-3` for this diagnostic only.
- Compute KL(clean ‖ updated) over the full vocabulary and compare each intervention with a paired clean forward pass. Validation used FP32 with PyTorch reference attention and convolution kernels. The median zero-step KL was `2.33e-11` versus `2.31e-8` in an earlier fast-kernel check. That difference affected rankings at the two smallest Muon rates.
- The CSV's `lower` and `upper` columns are descriptive 95% intervals for ΔNLL from 2,000 paired bootstrap resamples of the 16 validation prefixes. They condition on one gradient batch and do not correct for multiple comparisons.

## Short generation check

Test four selected sites on eight further prompts with greedy decoding, no repetition penalty and up to 128 new tokens. The [generation results](generation-summary.csv) measure the mean fraction of four-token windows already seen in each continuation. The clean model scored 7.1%.

![Repeated four-gram percentages and counts of changed continuations for four output matrices](repetition.png)

AdamW `1e-4` on block 31's MLP raised mean repetition to 8.3%. Only two prompts had more repetition, one had less and five were unchanged. Muon at `1e-4` and `1e-3` produced the same tokens as the clean model on all tested prompts and sites. No continuation contained three consecutive copies of a unit at least four tokens long.

This diagnostic does not cover accumulated momentum, joint parameter updates, MTP gradients or long generations. It cannot establish which projections caused loops in earlier training. Recheck the assignment after warm-up on your own loss and generation tasks.
