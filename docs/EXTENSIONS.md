# Further experiments

1. **Sample new sources.** Repeat the chapter-held-out study on several independently licensed authors or publications. Freeze preprocessing and the tokenizer before testing on a new source. Estimate uncertainty over source groups as well as training seeds.
2. **Control the distribution of history lengths.** The fixed, varied-final and all-offset samplers have different length histograms. Reweight or stratify targets to match an intended inference histogram and measure the change on paired evaluation targets. Include sampling overhead and effective targets per update.
3. **Separate tokenizer vocabulary from raw context.** Compare the measured 32-token windows with experiments that approximately match raw visible bytes and parameter counts. Preserve complete UTF-8 characters when defining any text-level cap.
4. **Measure causal influence.** Change a known input token while holding position IDs and the rest of the window fixed. Compare changes in next-token log probabilities across heads, layers and prompts. Treat attention weights as one intermediate quantity.
5. **Study longer-context compute.** Profile the reference forward and generation paths before adding caching. Learned positions reset when a sliding window moves. An optimized implementation needs logit-equivalence checks through that boundary.

The lab's experiments concern how model and data choices affect prediction. For random search, Bayesian optimization, early-stopping search and comparisons of search algorithms, see [llm-tuning](https://github.com/IvanHalim/llm-tuning).
