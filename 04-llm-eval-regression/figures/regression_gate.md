### Regression gate: no_table_ops vs full_solver (threshold 3%)

**Result: FAIL**

| question type | baseline | candidate | delta | status |
|---|---|---|---|---|
| add | 1.00 | 1.00 | +0.00 | ok |
| divide | 0.98 | 0.98 | +0.00 | ok |
| multiply | 1.00 | 1.00 | +0.00 | ok |
| subtract | 1.00 | 1.00 | +0.00 | ok |
| table_average | 0.00 | 0.00 | +0.00 | ok |
| table_max | 0.67 | 0.00 | -0.67 | REGRESSION |
| table_min | 1.00 | 0.00 | -1.00 | REGRESSION |
| table_sum | 0.00 | 0.00 | +0.00 | ok |

### Regression gate: broken_subtract vs full_solver (threshold 3%)

**Result: FAIL**

| question type | baseline | candidate | delta | status |
|---|---|---|---|---|
| add | 1.00 | 1.00 | +0.00 | ok |
| divide | 0.98 | 0.92 | -0.06 | REGRESSION |
| multiply | 1.00 | 0.89 | -0.11 | REGRESSION |
| subtract | 1.00 | 0.10 | -0.90 | REGRESSION |
| table_average | 0.00 | 0.00 | +0.00 | ok |
| table_max | 0.67 | 0.67 | +0.00 | ok |
| table_min | 1.00 | 1.00 | +0.00 | ok |
| table_sum | 0.00 | 0.00 | +0.00 | ok |
