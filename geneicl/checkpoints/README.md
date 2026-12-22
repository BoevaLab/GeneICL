# GeneICL checkpoints

The GeneICL checkpoints. The pip package ships `geneicl.CKPT_CLS`, `geneicl.CKPT_REG` and `geneicl.CKPT_V1`; seeds 1
and 2 and the 1.1.0 checkpoints are only in this repository (PyPI's file-size limit), so use a git checkout for them.
Baseline weights live in `eval/benchmark/weights/` (see its README).
SHA-256 = first 16 hex characters of the file's checksum (`sha256sum <file>`).

## GeneICL (ours) — tracked

| file | in the pip package | notes | SHA-256 |
|---|---|---|---|
| `GeneICL_clf_0.pt` / `_1.pt` / `_2.pt` | `_0` (`CKPT_CLS`, default for classification) | **GeneICL classification** (since 1.2.0): trained on classification tasks only, z-scored inputs, 4 query-context tokens per encoder block, 20k steps, seeds 0/1/2 | `51088db65f7b0423` / `bb88242baa175e29` / `77fdd20c038f4e31` |
| `GeneICL_reg_0.pt` / `_1.pt` / `_2.pt` | `_0` (`CKPT_REG`, default for regression and survival) | **GeneICL regression** (since 1.2.0): trained on regression tasks only (MSE), the same inputs and query context, Gaussian rank label encoding, 20k steps, seeds 0/1/2 | `c29ed4bac3f768ff` / `5f54f17788b3060d` / `7a6bc8f77be65f98` |
| `C20RFbal_s0.pt` / `_s1.pt` / `_s2.pt` | no (`CKPT_CLS_V11`) | **GeneICL 1.1.0 classification**: trained on classification tasks only, rank-Gauss input encoding (each gene's ECDF against the support rows, probit-transformed), 32 learned Fourier features of the PC scores, class-balanced cross-entropy, 20k steps, seeds 0/1/2 | `7ccbd7b8d9f6a435` / `6f5e4b4271ddaea3` / `a41cf8b3e02610ac` |
| `R20RFs20Yv_s0.pt` / `_s1.pt` / `_s2.pt` | no (`CKPT_REG_V11`) | **GeneICL 1.1.0 regression**: trained on regression tasks only (MSE), the same input encoding and Fourier features, rank + value label encoding (Gaussian rank scores plus the standardized label value), 20k steps, seeds 0/1/2 | `e9c40821dfbab523` / `66840e08819289c4` / `c089f6f908f8e803` |
| `trm_segmented8_s0.pt` | yes (`CKPT_V1`) | **GeneICL v1.0.0** (the paper's model): one model for classification and regression, z-scored inputs, segmented recurrent model, depth 8, nhead=8, encoder without the gene->CLS FFN (`enc_cls_ffn=false`), seed 0 (seeds 1/2: the `v1.0.0` tag) | `033e0981e936557a` |

All families share the architecture. Since 1.2.0 the files hold only the weights inference runs: 4.15M parameters
for `GeneICL_clf`, 4.13M for `GeneICL_reg` (with the query-context blocks), 3.72M / 3.71M for `C20RFbal` /
`R20RFs20Yv`, 4.24M for `trm_segmented8`. Removed: the never-run looped ICL block (`loop_layers`, ~2.1M) and
`trm_continue_head` that training keeps for its seeded initialization, and in a task-specific checkpoint the other
task's label embeddings and output head (`arch["task"]`). `model.load_ckpt` drops the same entries from a full
training state dict, so those load too. A classification checkpoint cannot run regression and vice versa;
`trm_segmented8` does both. `GeneICL(mode, ckpt=geneicl.CKPT_V1, inference="fast")` is the v1.0.0 default (one
forward pass): the runner uses no extra input views on `trm_segmented8`.

`eval/benchmark/benchmark.py` defaults to `GeneICL_clf_0.pt` on classification tasks and `GeneICL_reg_0.pt` on
regression tasks (`GENEICL_DEFAULT_CKPT`).
