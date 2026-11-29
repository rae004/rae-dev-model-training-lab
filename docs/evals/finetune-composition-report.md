# Dataset composition report

Total pairs: **1183**

## Shape proportions

| shape | count | share |
| --- | --- | --- |
| chat | 227 | 19.2% |
| decline | 180 | 15.2% |
| review | 236 | 19.9% |
| transform | 540 | 45.6% |

## Mutation-rule coverage

Default minimum per rule: 30

| rule | count | minimum | meets minimum |
| --- | --- | --- | --- |
| backcompat_alias | 32 | 30 | yes |
| commented_out_code | 32 | 30 | yes |
| concrete_annotation | 22 | 20 | yes |
| defensive_validation | 32 | 30 | yes |
| noise_comments | 32 | 30 | yes |

## Source repositories

| repo | pairs |
| --- | --- |
| thealgorithms-python | 863 |
| rae-budget | 101 |
| rae-time-tracker-and-invoice | 97 |
| ai-security-digest | 56 |
| typescript | 43 |
| fastapi | 23 |

## Token-length histogram (full record)

| bucket | records |
| --- | --- |
| <= 1024 | 129 |
| <= 2048 | 335 |
| <= 4096 | 481 |
| <= 512 | 38 |
| <= 8192 | 200 |
