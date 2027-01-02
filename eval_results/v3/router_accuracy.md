# Router accuracy

Category guessed by each router against the `main_category` label; no LLM involved.
kNN: majority of the 5 most similar `historical_fixes` records, no category or platform filter, ties to the most similar neighbor. Leave-one-out is on.

| dataset | router | correct | accuracy |
|---|---|---|---|
| jenkins | keyword | 46/100 | 0.4600 |
| jenkins | knn | 84/100 | 0.8400 |
| fault injection | keyword | 5/15 | 0.3333 |
| fault injection | knn | 2/15 | 0.1333 |

## jenkins: keyword

| true \ guessed | build_artifact | dependency | merge_conflict | signing | authentication | resource | total | recall |
|---|---|---|---|---|---|---|---|---|
| build_artifact | 18 | 1 | 0 | 0 | 0 | 20 | 39 | 0.46 |
| dependency | 10 | 0 | 0 | 0 | 0 | 0 | 10 | 0.00 |
| merge_conflict | 0 | 0 | 21 | 0 | 0 | 1 | 22 | 0.95 |
| signing | 1 | 0 | 0 | 0 | 0 | 1 | 2 | 0.00 |
| authentication | 2 | 0 | 0 | 0 | 0 | 0 | 2 | 0.00 |
| resource | 15 | 3 | 0 | 0 | 0 | 7 | 25 | 0.28 |
| total | 46 | 4 | 21 | 0 | 0 | 29 | 100 | |

## jenkins: knn

| true \ guessed | build_artifact | dependency | merge_conflict | signing | authentication | resource | total | recall |
|---|---|---|---|---|---|---|---|---|
| build_artifact | 33 | 0 | 1 | 0 | 0 | 5 | 39 | 0.85 |
| dependency | 1 | 9 | 0 | 0 | 0 | 0 | 10 | 0.90 |
| merge_conflict | 0 | 0 | 21 | 0 | 0 | 1 | 22 | 0.95 |
| signing | 1 | 0 | 0 | 0 | 0 | 1 | 2 | 0.00 |
| authentication | 0 | 2 | 0 | 0 | 0 | 0 | 2 | 0.00 |
| resource | 4 | 0 | 0 | 0 | 0 | 21 | 25 | 0.84 |
| total | 39 | 11 | 22 | 0 | 0 | 28 | 100 | |

## fault injection: keyword

| true \ guessed | build_artifact | dependency | merge_conflict | signing | authentication | resource | total | recall |
|---|---|---|---|---|---|---|---|---|
| build_artifact | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| dependency | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| merge_conflict | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| signing | 3 | 0 | 0 | 3 | 0 | 3 | 9 | 0.33 |
| authentication | 1 | 0 | 0 | 0 | 2 | 3 | 6 | 0.33 |
| resource | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| total | 4 | 0 | 0 | 3 | 2 | 6 | 15 | |

## fault injection: knn

| true \ guessed | build_artifact | dependency | merge_conflict | signing | authentication | resource | total | recall |
|---|---|---|---|---|---|---|---|---|
| build_artifact | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| dependency | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| merge_conflict | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| signing | 6 | 0 | 0 | 0 | 0 | 3 | 9 | 0.00 |
| authentication | 3 | 0 | 0 | 0 | 2 | 1 | 6 | 0.33 |
| resource | 0 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| total | 9 | 0 | 0 | 0 | 2 | 4 | 15 | |
