# RAG chunking experiment

Run on 2026-12-17 by `python -m scripts.rag_experiment`.
Every number below comes from that run; none is typed by hand.

## Corpus

| Source | Approximate tokens |
| --- | --- |
| `README.md` | 5541 |
| `anomaly-methods.md` | 759 |
| `data-quality.md` | 433 |
| `platform-api.md` | 572 |
| `sensor-types.md` | 481 |
| **total** | **7786** |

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
| `BAAI/bge-small-en-v1.5` | 300 | 31 | 0.90 | 1.00 | 0.950 | 8.38 | 12 |
| `BAAI/bge-small-en-v1.5` | 800 | 12 | 0.80 | 1.00 | 0.883 | 3.98 | 12 |
| `sentence-transformers/all-MiniLM-L6-v2` | 300 | 31 | 0.90 | 1.00 | 0.950 | 2.28 | 7 |
| `sentence-transformers/all-MiniLM-L6-v2` | 800 | 12 | 0.70 | 1.00 | 0.833 | 0.82 | 7 |

## Rank of the first correct chunk, per question

| Question | bge-small-en-v1.5 300 | bge-small-en-v1.5 800 | all-MiniLM-L6-v2 300 | all-MiniLM-L6-v2 800 |
| --- | --- | --- | --- | --- |
| How is the z-score threshold used to flag an anomaly? | 1 | 1 | 1 | 1 |
| What multiplier does the IQR check use for its fences? | 1 | 1 | 1 | 1 |
| Why does the spike check use the median of the previous readings? | 1 | 1 | 1 | 1 |
| What temperature range is plausible before a row is rejected? | 1 | 3 | 2 | 2 |
| Is vibration measured in a physical unit? | 1 | 1 | 1 | 1 |
| How are the weights in the quality score set? | 1 | 1 | 1 | 1 |
| When does the cleaner interpolate a missing value? | 1 | 1 | 1 | 1 |
| Which endpoints does the platform expose? | 1 | 1 | 1 | 2 |
| What status code comes back for a quality report on an unfinished job? | 2 | 2 | 1 | 3 |
| How do I run the tests and which Python versions does CI use? | 1 | 1 | 1 | 1 |

## What the numbers say

- At 300-token chunks (31 chunks) hit@1 was 0.90 across 2 models, with MRR 0.950.
- At 800-token chunks (12 chunks) hit@1 was 0.70 and 0.80 across 2 models, with MRR 0.833 to 0.883.

Chunk size moved hit@1 by up to 0.10: 300-token chunks reached 0.90 at their best against 0.80 at 800 tokens. Across models, hit@1 at 800 tokens ran from 0.70 to 0.80.

On speed, `sentence-transformers/all-MiniLM-L6-v2` built the index in 0.82s against 8.38s for `BAAI/bge-small-en-v1.5` (10.2x).
Quality did not tie at every size, so speed alone does not settle the default: at 800 tokens hit@1 ran from 0.70 to 0.80.

hit@3 was 1.00 in every configuration. With a corpus of 7786 tokens, three chunks cover a large share of the whole corpus, so hit@3 cannot discriminate here. That is a property of the corpus size, not of the retrieval, and it is why hit@1 and MRR carry the conclusion.

Where the right document was not ranked first, this is what came first:

| Question | Configuration | Rank of right doc | Document ranked first |
| --- | --- | --- | --- |
| What temperature range is plausible before a row is rejected? | `bge-small-en-v1.5` 800 | 3 | `data-quality.md` |
| What temperature range is plausible before a row is rejected? | `all-MiniLM-L6-v2` 300 | 2 | `data-quality.md` |
| What temperature range is plausible before a row is rejected? | `all-MiniLM-L6-v2` 800 | 2 | `data-quality.md` |
| Which endpoints does the platform expose? | `all-MiniLM-L6-v2` 800 | 2 | `README.md` |
| What status code comes back for a quality report on an unfinished job? | `bge-small-en-v1.5` 300 | 2 | `data-quality.md` |
| What status code comes back for a quality report on an unfinished job? | `bge-small-en-v1.5` 800 | 2 | `data-quality.md` |
| What status code comes back for a quality report on an unfinished job? | `all-MiniLM-L6-v2` 800 | 3 | `README.md` |

## Caveats

- 10 questions is a small sample. One question moving changes hit@1 by 0.10.
- Tokens are counted as words plus punctuation marks, not with a real BPE tokenizer. Both chunk sizes use the same counter, so the comparison holds, but the numbers are not what a provider would bill.
- One run, one machine, CPU only. Build time and query time are indicative, not a benchmark.
- The questions were written against documents the author also wrote, which flatters both models. Questions from a real user would be messier.
