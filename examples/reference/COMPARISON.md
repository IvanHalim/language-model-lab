# Controlled comparison

250 updates per neural run; seeds [7, 19]; validation split.

Fixed update budget, not equal compute. Perplexity is comparable only within a tokenizer.
Bits/byte uses natural-text UTF-8 bytes and includes EOS cost. Synthetic corpus; no general-language claim.

| Condition | Validation NLL | Bits/byte | Parameters |
|---|---:|---:|---:|
| mlp_char_c16 | 0.7177 | 1.0416 | 54,924 |
| gpt_char_c16 | 1.7416 | 2.5279 | 16,096 |
| gpt_char_c32 | 1.9088 | 2.7706 | 16,608 |
| gpt_byte_c32 | 1.9428 | 2.8199 | 30,432 |
| gpt_bpe_c32 | 2.1913 | 2.1414 | 32,480 |
