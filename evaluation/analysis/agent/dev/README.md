# Study B label check (dev)

`study_b_label_audit.csv`: 20 random labelled answers from the Study B **dev** run (`evaluation/scripts/calc_report.py --split dev
--audit 20`, seed 0). A team member who did not write the scorer reads each row and fills `reviewer_agrees` (Y/N) and,
for N, `reviewer_note`: is the `label` right for this answer, given the true z (`true_z`) and reference?

Labels, first matching rule wins (docs/design/evaluation_design.md, Study B scoring):
`invalid` (no usable answer), `ok`, `no_flag_out_of_range` / `number_out_of_range` (an age past 240 months must get
a warning and no number), `abstained` (no number on an item that has one), `wrong_reference` (WHO vs CDC),
`unit_error` (inches or pounds read as cm or kg), `unresolved` (wrong, cause not visible), `arithmetic` (right
reference and units, z off by more than 0.05).

The report states the agreement (for example 19/20) and that the check was done after test scoring.
