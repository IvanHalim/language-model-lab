# References and acknowledgments

The project's source, teaching corpus, and notebooks were written for this release.
These primary references inform the educational design; no external repository is
vendored and no third-party text corpus is redistributed.

- Vaswani et al., **Attention Is All You Need** (2017):
  https://arxiv.org/abs/1706.03762 — scaled dot-product and multi-head attention.
- Bengio et al., **A Neural Probabilistic Language Model** (2003):
  https://www.jmlr.org/papers/v3/bengio03a.html — learned embeddings with neural prediction.
- Sennrich et al., **Neural Machine Translation of Rare Words with Subword Units** (2016):
  https://aclanthology.org/P16-1162/ — subword BPE. This project's byte-level,
  no-pretokenization variant is educational and differs from that original method.
- Andrej Karpathy, **build-nanogpt**:
  https://github.com/karpathy/build-nanogpt — a from-scratch GPT teaching reference.
- Hugging Face, **LLM Course**:
  https://huggingface.co/learn/llm-course/chapter1/1 — broader NLP and Transformer learning context.
- PyTorch, **Cross entropy**:
  https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html
- PyTorch, **Reproducibility**:
  https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch, **Serialization**:
  https://docs.pytorch.org/docs/stable/notes/serialization.html

The implementation deliberately favors visible operations and tests over matching
a named production architecture exactly. It is not an OpenAI product or a reproduction
of ChatGPT's proprietary training data, weights, or complete training process.
