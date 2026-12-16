# RAG chunking experiment

Run on 2026-12-16 by `python -m scripts.rag_experiment`.
Every number below comes from that run; none is typed by hand.

## Corpus

| Source | Approximate tokens |
| --- | --- |
| `README.md` | 3953 |
| `anomaly-methods.md` | 676 |
| `data-quality.md` | 433 |
| `platform-api.md` | 572 |
| `sensor-types.md` | 481 |
| **total** | **6115** |

## What was measured

Four configurations: 2 chunk sizes (300 and 800 tokens) crossed with 2 embedding models, each asked the same 10 questions. Chunks are packed by whole sentences with a 40-token tail overlap, so no answer is cut in half.

- **hit@1**: the top chunk comes from the document that should answer the question.
- **hit@3**: one of the top three chunks does.
- **MRR**: the mean of 1/rank of the first correct chunk, so rank 1 counts
  more than rank 3. It is the metric that separates configurations when
  hit@3 saturates.

## Results

| Model | Chunk tokens | Chunks | hit@1 | hit@3 | MRR | Build (s) | Mean query (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | 300 | 28 | 0.90 | 1.00 | 0.950 | 5.30 | 9 |
| `BAAI/bge-small-en-v1.5` | 800 | 10 | 0.80 | 1.00 | 0.900 | 2.30 | 8 |
| `sentence-transformers/all-MiniLM-L6-v2` | 300 | 28 | 0.90 | 1.00 | 0.950 | 1.41 | 4 |
| `sentence-transformers/all-MiniLM-L6-v2` | 800 | 10 | 0.80 | 1.00 | 0.900 | 0.44 | 4 |

## Rank of the first correct chunk, per question

| Question | bge-small-en-v1.5 300 | bge-small-en-v1.5 800 | all-MiniLM-L6-v2 300 | all-MiniLM-L6-v2 800 |
| --- | --- | --- | --- | --- |
| How is the z-score threshold used to flag an anomaly? | 1 | 1 | 1 | 1 |
| What multiplier does the IQR check use for its fences? | 1 | 1 | 1 | 1 |
| Why does the spike check use the median of the previous readings? | 1 | 1 | 1 | 1 |
| What temperature range is plausible before a row is rejected? | 1 | 2 | 2 | 2 |
| Is vibration measured in a physical unit? | 1 | 1 | 1 | 1 |
| How are the weights in the quality score set? | 1 | 1 | 1 | 1 |
| When does the cleaner interpolate a missing value? | 1 | 1 | 1 | 1 |
| Which endpoints does the platform expose? | 1 | 1 | 1 | 2 |
| What status code comes back for a quality report on an unfinished job? | 2 | 2 | 1 | 1 |
| How do I run the tests and which Python versions does CI use? | 1 | 1 | 1 | 1 |

## What the numbers say

- At 300-token chunks (28 chunks) hit@1 was 0.90 across 2 models, with MRR 0.950.
- At 800-token chunks (10 chunks) hit@1 was 0.80 across 2 models, with MRR 0.900.

Chunk size moved hit@1 more than the model did: 300-token chunks reached 0.90 against 0.80 at 800 tokens, while the two models matched each other at each size.

On speed, `sentence-transformers/all-MiniLM-L6-v2` built the index in 0.44s against 5.30s for `BAAI/bge-small-en-v1.5` (12.1x). Quality tied, so on this corpus the cheaper model is the better default, and that is worth revisiting only if a larger corpus separates them.

hit@3 was 1.00 in every configuration. With a corpus of 6115 tokens, three chunks cover a large share of the whole corpus, so hit@3 cannot discriminate here. That is a property of the corpus size, not of the retrieval, and it is why hit@1 and MRR carry the conclusion.

Where the right document was not ranked first, this is what came first:

| Question | Configuration | Rank of right doc | Document ranked first |
| --- | --- | --- | --- |
| What temperature range is plausible before a row is rejected? | `bge-small-en-v1.5` 800 | 2 | `data-quality.md` |
| What temperature range is plausible before a row is rejected? | `all-MiniLM-L6-v2` 300 | 2 | `data-quality.md` |
| What temperature range is plausible before a row is rejected? | `all-MiniLM-L6-v2` 800 | 2 | `data-quality.md` |
| Which endpoints does the platform expose? | `all-MiniLM-L6-v2` 800 | 2 | `README.md` |
| What status code comes back for a quality report on an unfinished job? | `bge-small-en-v1.5` 300 | 2 | `data-quality.md` |
| What status code comes back for a quality report on an unfinished job? | `bge-small-en-v1.5` 800 | 2 | `data-quality.md` |

## Caveats

- 10 questions is a small sample. One question moving changes hit@1 by 0.10.
- Tokens are counted as words plus punctuation marks, not with a real BPE tokenizer. Both chunk sizes use the same counter, so the comparison holds, but the numbers are not what a provider would bill.
- One run, one machine, CPU only. Build time and query time are indicative, not a benchmark.
- The questions were written against documents the author also wrote, which flatters both models. Questions from a real user would be messier.
