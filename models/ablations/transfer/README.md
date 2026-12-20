# Table 16 · Training population

Each variant includes `results.csv`, a configuration and three seed indexes. The indexes resolve all required files relative to the repository root, including shared weights.

| ID | Change | Files per seed | New files across seeds |
|---|---|---:|---:|
| [Personal_CP](Personal_CP/) | Fit CPFN individually | 61 | 72 |
| [Hold_CP](Hold_CP/) | Exclude target from CPFN | 61 | 72 |
| [Hold_P](Hold_P/) | Exclude target from PCTP | 50 | 36 |
| [Hold_both](Hold_both/) | Exclude from both | 72 | 0 |
