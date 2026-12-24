## Aggregate

| metric | strict | severity-only |
| --- | ---:| ---:|
| Macro precision | 0.508 | 0.553 |
| Macro recall    | 0.636 | 0.727 |
| Macro F1        | 0.536 | 0.597 |

- **Verdict accuracy:** 0.818  (9 of 11)

### Recall by category (strict)

| category | recall |
| --- | ---:|
| bug | 1.000 |
| design | 0.000 |
| performance | 1.000 |
| readability | 1.000 |
| security | 1.000 |
| test-gap | 0.000 |

## Per-case

| case | ref | model | strict matched | strict P/R/F1 | sev-only matched | sev-only P/R/F1 | verdict |
| --- | ---:| ---:| ---:| ---:| ---:| ---:| :---:|
| off-by-one-loop | 1 | 1 | 1 | 1.00/1.00/1.00 | 1 | 1.00/1.00/1.00 | ✓ |
| retry-on-auth-failure | 1 | 1 | 1 | 1.00/1.00/1.00 | 1 | 1.00/1.00/1.00 | ✓ |
| sql-injection | 1 | 1 | 1 | 1.00/1.00/1.00 | 1 | 1.00/1.00/1.00 | ✓ |
| hardcoded-secret | 1 | 1 | 1 | 1.00/1.00/1.00 | 1 | 1.00/1.00/1.00 | ✓ |
| new-function-no-tests | 1 | 2 | 0 | 0.00/0.00/0.00 | 1 | 0.50/1.00/0.67 | ✓ |
| god-function | 1 | 0 | 0 | 0.00/0.00/0.00 | 0 | 0.00/0.00/0.00 | ERR |
| n-plus-one | 1 | 4 | 1 | 0.25/1.00/0.40 | 1 | 0.25/1.00/0.40 | ✗ |
| cryptic-names | 1 | 3 | 1 | 0.33/1.00/0.50 | 1 | 0.33/1.00/0.50 | ✓ |
| lgtm-rename-only | 0 | 0 | 0 | 1.00/1.00/1.00 | 0 | 1.00/1.00/1.00 | ✓ |
| lgtm-typing-improvement | 0 | 1 | 0 | 0.00/0.00/0.00 | 0 | 0.00/0.00/0.00 | ✓ |
| lgtm-test-added-with-feature | 0 | 2 | 0 | 0.00/0.00/0.00 | 0 | 0.00/0.00/0.00 | ✓ |

## Errored cases

- **god-function**: invalid category 'error'; valid values: ['bug', 'security', 'performance', 'typing', 'test-gap', 'design', 'readability']
