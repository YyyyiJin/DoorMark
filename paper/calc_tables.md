**Table 5.** Study B: calculator audit, 301 test items.

| Method | Items | Invalid | Silent failure | Silent, clean | Silent, trap | z MAE | Exact (z within 0.05) | Percentile within 1 | Correct abstain (age > 240 m) | Used a tool |
|---|---|---|---|---|---|---|---|---|---|---|
| always z = 0 | 301 | 0.0% (0/301) | 79.4% (239/301) | 77.0% (154/200) | 84.2% (85/101) | 0.967 (n=276) | 4.3% (12/276) | 1.8% (5/276) | 0.0% (0/25) | 0.0% (0/301) |
| naive code | 301 | 0.0% (0/301) | 8.3% (25/301) | 0.0% (0/200) | 24.8% (25/101) | 0.986 (n=276) | 90.9% (251/276) | 90.9% (251/276) | 100.0% (25/25) | 0.0% (0/301) |
| agent, no tools | 301 | 0.3% (1/301) | 38.9% (117/301) | 39.0% (78/200) | 38.6% (39/101) | 0.738 (n=176) | 5.7% (10/176) | 10.2% (18/176) | 100.0% (25/25) | 0.0% (0/301) |
| agent, calculator | 301 | 0.0% (0/301) | 2.0% (6/301) | 1.5% (3/200) | 3.0% (3/101) | 0.125 (n=275) | 97.8% (269/275) | 97.8% (269/275) | 96.0% (24/25) | 97.7% (294/301) |

**Table 5b.** Study B: silent failures by item type.

| Method | clean | imperial | boundary | out_of_range | extreme |
|---|---|---|---|---|---|
| always z = 0 | 77.0% (154/200) | 56.0% (14/25) | 80.8% (21/26) | 100.0% (25/25) | 100.0% (25/25) |
| naive code | 0.0% (0/200) | 100.0% (25/25) | 0.0% (0/26) | 0.0% (0/25) | 0.0% (0/25) |
| agent, no tools | 39.0% (78/200) | 48.0% (12/25) | 57.7% (15/26) | 0.0% (0/25) | 48.0% (12/25) |
| agent, calculator | 1.5% (3/200) | 8.0% (2/25) | 0.0% (0/26) | 4.0% (1/25) | 0.0% (0/25) |

**Table 5c.** Study B: failure labels (count).

| Method | ok | invalid | abstained | no_flag_out_of_range | number_out_of_range | wrong_reference | unit_error | unresolved | arithmetic |
|---|---|---|---|---|---|---|---|---|---|
| always z = 0 | 12 | 0 | 0 | 25 | 0 | 2 | 0 | 21 | 241 |
| naive code | 276 | 0 | 0 | 0 | 0 | 0 | 25 | 0 | 0 |
| agent, no tools | 35 | 1 | 99 | 0 | 0 | 2 | 0 | 15 | 149 |
| agent, calculator | 293 | 0 | 1 | 1 | 0 | 0 | 2 | 0 | 4 |

**H3** (silent-failure rate, calculator minus no tools): -36.9 points, 95% CI [-42.8, -30.8], 301 items from 94 children: supported
