# Web runs on rag24-test

Relevant = grade 2 or 3 for recall; nDCG uses the grades 0-3. Judged@10: share of the top 10 with a grade (unjudged counts as not relevant).

## official (86 topics)

| run | nDCG@10 | nDCG@20 | R(rel=2)@100 | Judged@10 |
|---|---|---|---|---|
| B1 | 0.3438 | 0.3345 | 0.1543 | 1.0000 |
| B2 | 0.3285 | 0.3014 | 0.1478 | 0.8081 |
| B3 | 0.6166 | 0.5984 | 0.3853 | 0.9163 |
| E0 | 0.0728 | 0.0554 | 0.0083 | 0.1940 |
| E4-b3-deepseek-v4.1-flash-think | 0.3447 | 0.2338 | 0.0494 | 0.4721 |
| E4-b3-gpt-6-luna-think | 0.3256 | 0.2190 | 0.0440 | 0.4683 |
| E4-b5-deepseek-v4.1-flash-think | 0.4350 | 0.3406 | 0.0853 | 0.5733 |
| E4-b5-gpt-6-luna-think | 0.4211 | 0.3249 | 0.0772 | 0.5448 |
| E4-b10-deepseek-v4.1-flash-think | 0.4961 | 0.4241 | 0.1416 | 0.6500 |
| E4-b10-gpt-6-luna-think | 0.4888 | 0.4122 | 0.1378 | 0.6372 |
| E4-b20-deepseek-v4.1-flash-think | 0.4986 | 0.4362 | 0.1559 | 0.6593 |
| E4-b20-gpt-6-luna-think | 0.5053 | 0.4302 | 0.1618 | 0.6535 |
| E4-b30-deepseek-v4.1-flash-think | 0.4986 | 0.4362 | 0.1559 | 0.6593 |
| E4-b30-gpt-6-luna-think | 0.5054 | 0.4306 | 0.1622 | 0.6535 |
| E4-b50-deepseek-v4.1-flash-think | 0.4986 | 0.4362 | 0.1559 | 0.6593 |
| E4-b50-gpt-6-luna-think | 0.5054 | 0.4306 | 0.1622 | 0.6535 |
| Vole (paper) | 0.5340 | 0.4835 | 0.2015 | 0.6430 |

## holes filled (86 topics)

| run | nDCG@10 | nDCG@20 | R(rel=2)@100 | Judged@10 |
|---|---|---|---|---|
| B1 | 0.3437 | 0.3341 | 0.1458 | 1.0000 |
| B2 | 0.3287 | 0.3030 | 0.1390 | 0.8093 |
| B3 | 0.6178 | 0.5989 | 0.3629 | 0.9198 |
| E0 | 0.0736 | 0.0558 | 0.0077 | 0.1963 |
| E4-b3-deepseek-v4.1-flash-think | 0.4918 | 0.3328 | 0.0544 | 1.0000 |
| E4-b3-gpt-6-luna-think | 0.4586 | 0.3094 | 0.0479 | 1.0000 |
| E4-b5-deepseek-v4.1-flash-think | 0.5913 | 0.4735 | 0.0927 | 1.0000 |
| E4-b5-gpt-6-luna-think | 0.5765 | 0.4515 | 0.0855 | 1.0000 |
| E4-b10-deepseek-v4.1-flash-think | 0.6564 | 0.5673 | 0.1538 | 1.0000 |
| E4-b10-gpt-6-luna-think | 0.6498 | 0.5604 | 0.1516 | 1.0000 |
| E4-b20-deepseek-v4.1-flash-think | 0.6598 | 0.5820 | 0.1695 | 1.0000 |
| E4-b20-gpt-6-luna-think | 0.6659 | 0.5788 | 0.1778 | 1.0000 |
| E4-b30-deepseek-v4.1-flash-think | 0.6598 | 0.5820 | 0.1695 | 1.0000 |
| E4-b30-gpt-6-luna-think | 0.6660 | 0.5792 | 0.1782 | 1.0000 |
| E4-b50-deepseek-v4.1-flash-think | 0.6598 | 0.5820 | 0.1695 | 1.0000 |
| E4-b50-gpt-6-luna-think | 0.6660 | 0.5792 | 0.1782 | 1.0000 |
| Vole (paper) | 0.6858 | 0.6607 | 0.2294 | 1.0000 |
