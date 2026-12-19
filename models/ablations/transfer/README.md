# Table 13 · Training population

Each variant contains a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [Personal_CP](Personal_CP/) | Fit CPFN individually | 61 | 72 |
| [Hold_CP](Hold_CP/) | Exclude target from CPFN | 61 | 72 |
| [Hold_P](Hold_P/) | Exclude target from PCTP | 50 | 36 |
| [Hold_both](Hold_both/) | Exclude from both | 72 | 0 |
| [Hold_both_none](Hold_both_none/) | Exclude from both, no CPFN interactions | 72 | 72 |
| [Hold_both_unit](Hold_both_unit/) | Exclude from both, unit CPFN gates | 72 | 72 |
