# results/

This folder is where the runs write their results. It currently holds the GeneICL v1.1 runs on the 52-task
benchmark, both inference modes x seeds 0/1/2 (all 260 folds each):

| tag | mode | classification mean AUROC (27 tasks) | regression mean Spearman (25 tasks) |
|---|---|---|---|
| `geneicl_s0` / `_s1` / `_s2` | GeneICL (`geneicl_inference=normal`) | 0.754 / 0.750 / 0.750 | 0.546 / 0.544 / 0.545 |
| `geneicl_fast_s0` / `_s1` / `_s2` | GeneICL-Fast (`geneicl_inference=fast`) | 0.745 / 0.742 / 0.745 | 0.544 / 0.545 / 0.542 |

Means are over tasks of the per-task mean over folds. `slurm/` holds the job script (`geneicl_v1.1.sbatch`, one RTX
4090, 4 cores, 16 GB per run) and the six job logs. No baseline results and no `main_table.csv` yet.

    results/                   the runs read by make_main_table.yaml (GeneICL, in-context FMs, FM probes, tuned classical)
    results/main_table.csv, main_table_extra.csv   make_main_table.py output

One file per (model, task type), written directly by `benchmark.py`:

    <model>_<task_type>.csv          per-fold metric panel (the table/aggregation input)
    <model>_regression.oof.csv       per-sample OOF predictions   -> pooled-OOF R2
    <model>_classification.clfoof.npz  per-sample class probabilities -> ensembles, calibration

`overwrite=true` (default) deletes both `out=` CSVs before running. `overwrite=false` resumes: cached folds are
kept, missing folds and folds whose CV split changed since the cached run are re-scored. Companions are always merged per (model, task_id, fold),
never wiped.

GeneICL tags: `geneicl_s<seed>` (`geneicl_inference=normal`) and `geneicl_fast_s<seed>` (`geneicl_inference=fast`),
seeds 0/1/2 (`geneicl/checkpoints/C20RFbal_s<seed>.pt` on classification tasks, `R20RFs20Yv_s<seed>.pt` on regression
tasks).
