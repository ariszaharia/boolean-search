# The confirmatory tests with the open-weights model (deepseek-v4.1-flash), exploratory

Same tests, rules and Holm family as results/analysis/confirmatory.md; only the LLM runs change. The verdicts of record stay GPT-6 Luna's.

| test | n | A | B | A - B [95% CI] | p | Holm p | significant |
|---|---|---|---|---|---|---|---|
| H1 precision, constraint, E1 - B1 | 51 | 0.627 | 0.532 | +0.095 [+0.029, +0.174] | 0.0089 | 0.0445 | yes |
| H2 recall@100, paraphrase, E1 - B1 | 15 | 0.700 | 0.367 | +0.333 [+0.133, +0.600] | 0.0106 | 0.0445 | yes |
| H3 nDCG@10, exclusion, E2 - B1 (reranked) | 24 | 0.414 | 0.458 | -0.043 [-0.184, +0.098] | 0.5513 | 1.0000 | no |
| H3 nDCG@10, identifier, E2 - B1 (reranked) | 21 | 0.952 | 0.965 | -0.012 [-0.125, +0.070] | 0.8914 | 1.0000 | no |
| H4 recall@100, test, E2 - E1 | 252 | 0.696 | 0.547 | +0.149 [+0.107, +0.194] | 0.0001 | 0.0007 | yes |
| H4 recall@100, targeted, E2 - E1 | 84 | 0.712 | 0.593 | +0.119 [+0.060, +0.190] | 0.0018 | 0.0108 | yes |
| H9 nDCG@10, test, E3 - E1 | 180 | 0.718 | 0.727 | -0.009 [-0.030, +0.011] | 0.3930 | 1.0000 | no |

## H7 (after MedCPT at N = 100, test; margin 0.03)

| comparison | n | E2 | baseline | E2 - baseline [95% CI] | equivalent |
|---|---|---|---|---|---|
| E2 - B1 (reranked) | 252 | 0.677 | 0.808 | -0.131 [-0.172, -0.090] | no |
| E2 - B3 (reranked) | 252 | 0.677 | 0.793 | -0.115 [-0.157, -0.073] | no |

## H8 (E2 / agent nDCG@10, test, not reranked; threshold 0.80, primary budget 10)

| budget | ratio [95% CI] | share of resamples below 0.80 |
|---|---|---|
| 3 | 0.863 [0.808, 0.918] | 0.013 |
| 5 | 0.810 [0.754, 0.864] | 0.357 |
| 10 | 0.767 [0.710, 0.823] | 0.870 |

## Verdicts

| hypothesis | GPT-6 Luna (of record) | deepseek-v4.1-flash | same |
|---|---|---|---|
| H1 | falsified | holds | no |
| H2 | falsified | falsified | yes |
| H3 | falsified | falsified | yes |
| H4 | holds | holds | yes |
| H7 | not falsified; equivalence not shown | not falsified; equivalence not shown | yes |
| H8 | holds | falsified | no |
| H9 | holds | holds | yes |
