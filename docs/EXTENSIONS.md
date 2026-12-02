# After v1

Keep extensions small enough that you can explain and test their effects.

1. **Real corpus study.** Add a licensed text corpus, a source-aware split, and a
   data card. Keep the n-gram baseline; compare learning curves and failure cases.
2. **Efficient sequence training.** Supervise many positions per sequence rather
   than one final target. Add padding/causal-loss tests and match target budgets
   when comparing against v1. This is a change in training protocol.
3. **Tokenizer investigation.** Add a larger BPE vocabulary or a production
   tokenizer as an optional dependency. Compare bits/byte, context coverage,
   parameters, memory, and runtime rather than perplexity alone.
4. **Small pretrained-model instruction tuning.** Use a separately licensed model
   and documented instruction data. Treat this as a new stage with its own compute
   and evaluation requirements. Do not expect the synthetic v1 model to become a
   useful assistant by adding a chat window.
5. **Applied NLP branch.** Explore text classification, semantic retrieval, or
   stance detection using task-specific held-out data. Keep these experiments
   separate from the generative-model benchmarks and from Influence Observatory's
   application logic.

Not included in v1: pretrained downloads, fine-tuning adapters, RLHF/DPO, retrieval
augmentation, factual benchmarks, multi-GPU training, a KV cache, optimizer resume,
or production deployment. There are no placeholder implementations for those features.
