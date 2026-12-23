# Web runs on rag24-test

Relevant = grade 2 or 3 for recall; nDCG uses the grades 0-3. Judged@10: share of the top 10 with a grade (unjudged counts as not relevant).

## official (86 topics)

| run | nDCG@10 | nDCG@20 | R(rel=2)@100 | Judged@10 |
|---|---|---|---|---|
| B1 | 0.3438 | 0.3345 | 0.1543 | 1.0000 |
| B2 | 0.3285 | 0.3014 | 0.1478 | 0.8081 |
| B3 | 0.6166 | 0.5984 | 0.3853 | 0.9163 |
| E0 | 0.0728 | 0.0554 | 0.0083 | 0.1940 |
| Vole (paper) | 0.5340 | 0.4835 | 0.2015 | 0.6430 |

## holes filled (86 topics)

| run | nDCG@10 | nDCG@20 | R(rel=2)@100 | Judged@10 |
|---|---|---|---|---|
| B1 | 0.3438 | 0.3345 | 0.1485 | 1.0000 |
| B2 | 0.3289 | 0.3027 | 0.1420 | 0.8093 |
| B3 | 0.6175 | 0.5989 | 0.3718 | 0.9186 |
| E0 | 0.0736 | 0.0559 | 0.0080 | 0.1963 |
| Vole (paper) | 0.6863 | 0.6620 | 0.2355 | 1.0000 |
