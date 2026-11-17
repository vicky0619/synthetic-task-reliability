## Sample sizes

| Set | Sampled tasks | Pilot |
| --- | --- | --- |
| nemotron | 300 | 10 |
| terminalworld | 100 | 10 |
| tb2 | 89 | 10 |

Nemotron tasks excluded before sampling (missing required files): 731

## Nemotron sample by difficulty and category

| Category | easy | medium | total |
| --- | --- | --- | --- |
| data_processing | 17 | 17 | 34 |
| data_querying | 16 | 17 | 33 |
| data_science | 16 | 17 | 33 |
| debugging | 17 | 16 | 33 |
| dependency_management | 17 | 17 | 34 |
| file_operations | 16 | 17 | 33 |
| scientific_computing | 17 | 17 | 34 |
| security | 17 | 16 | 33 |
| software_engineering | 17 | 16 | 33 |
| **total** | 150 | 150 | 300 |

## Nemotron exclusions by difficulty and category

| Category | easy | medium | total |
| --- | --- | --- | --- |
| SWE-rebench | 5 | 0 | 5 |
| data_processing | 1 | 7 | 8 |
| data_querying | 12 | 5 | 17 |
| data_science | 1 | 3 | 4 |
| debugging | 0 | 71 | 71 |
| dependency_management | 61 | 48 | 109 |
| file_operations | 8 | 241 | 249 |
| scientific_computing | 57 | 158 | 215 |
| security | 12 | 9 | 21 |
| software_engineering | 8 | 24 | 32 |
| **total** | 165 | 566 | 731 |

## E7 sanity flags per set (a task can have several)

| Set | build_fail | noop_pass | ok | oracle_fail | oracle_timeout | unverified | verifier_broken |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nemotron | 0 | 1 | 0 | 0 | 0 | 265 | 34 |
| terminalworld | 6 | 0 | 71 | 23 | 0 | 0 | 0 |
| tb2 | 0 | 0 | 78 | 9 | 2 | 0 | 0 |
