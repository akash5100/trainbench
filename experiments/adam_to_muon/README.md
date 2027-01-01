# What Happens When You Run Muon on an AdamW-Pretrained Model?

Controlled Stage 1–2 diagnostic on `EleutherAI/pythia-160m` testing whether catastrophic forgetting under AdamW → Muon fine-tuning comes from disturbing the starved singular tail or the dominant top singular directions of $W_0$.

- **Blog Post:** [What Happens When You Run Muon on an AdamW-Pretrained Model?](https://akash5100.github.io/posts/2026-12-14-what_happens_when_you_run_muon_on_an_adamw-pretrained_model/)
- **W&B Report:** [adam_to_muon](https://forge.coreweave.com/wandb/akash5100-trainbench/adam_to_muon/reports/What-Happens-When-You-Run-Muon-on-an-AdamW-Pretrained-Model---VmlldzoxODQ0OTc0MA?accessToken=03lmm0uwft0jjog2vbn9pd2rw1j1n8uolb4bnwjo6n47t7jdzzs012v0hioy8gio)
- **Notebook:** [`adam-to-muon.ipynb`](adam-to-muon.ipynb)
- **Exported Logs:** [`records/`](records/)

## Summary

1. **Stage 1 (Embedding Confounder):** Under naive end-to-end comparisons (even after Moonlight `0.2 * sqrt(max(m, n))` RMS matching), standard AdamW hit the untied input embeddings and output head (47.6% of Pythia-160M's parameters) at 1× LR while Muon's helper AdamW ran at 0.25× LR. Adding a **Split-LR AdamW** control (0.25× on embeddings/1D, 1× on hidden 2D) reproduced the paper: AdamW matched and beat Muon on the learning–forgetting frontier.
2. **Stage 2 (`SubspaceMuon` Diagnostic):** Rotating momentum into a fixed, one-sided short-dimension singular basis $Q$ of $W_0$ before Newton–Schulz (`NS5`)—blocking the complementary directions, with `WD = 0.0` and post-hoc embedding/1D grafting back to $W_0$—showed the opposite of the initial hypothesis:
   - **50% splits (matched update stable rank ~136.5–141.8):** **Bot-50%** (blocking top 50%, updating bottom 50%) had the lowest pure-2D forgetting across `5e-5`, `7e-5`, and `1e-4`, beating both **Rand-50%** and **Top-50%** (with `Rand-50%` jumping above `Top-50%` at `5e-5`).
   - **Top-10% control (`Bot-90%` at `7e-5`):** blocking only the top 10% captured just **7.8%** of `Bot-50%`'s pure-2D forgetting reduction (forgetting stayed close to unconstrained Full-Muon, with higher update norm `7.67` vs. `5.93` and stable rank `~229.2` vs. `~138.0`), showing sensitivity extends beyond the top 10% into the 10%–50% singular directions.
   - **Pareto frontier:** at matched downstream GSM8K loss, none of the subspace splits beat simply lowering unconstrained Full-Muon's learning rate.

## Benchmark Setup

- **Model:** [`EleutherAI/pythia-160m`](https://huggingface.co/EleutherAI/pythia-160m) (AdamW-pretrained, 48 hidden 2D matrices + untied embeddings/head).
- **Pretraining Corpus ($L_{\text{PT}}$):** [`monology/pile-uncopyrighted`](https://huggingface.co/datasets/monology/pile-uncopyrighted) (CPT-style validation loss).
- **Fine-Tuning Corpus ($L_{\text{FT}}$):** GSM8K (20M tokens, 305 steps, global batch size 65,536 tokens, `seq_len = 1024`, `weight_decay = 0.0`, cosine schedule with 20-step warmup).

## Reproduction

Install the GPU stack from the repo root:

```bash
make setup-gpu
```

Run Stage 1 (Split-LR AdamW vs. Full-Muon) or Stage 2 (`SubspaceMuon`) via [`adam-to-muon.ipynb`](adam-to-muon.ipynb) on Modal A100 (`infra/run_modal.py`):

```bash
# Stage 1: Split-LR AdamW control (0.25x aux_lr on embed/1D)
modal run --detach infra/run_modal.py --spawn --gpu A100 --module experiments.adam_to_muon.train \
  --args "--dataset gsm8k --batch-size 16 --seq-len 1024 --train-tokens 20000000 --warmup-steps 20 --weight-decay 0.0 --compile --wandb --opt adamw --lr 3e-5 --aux-lr 7.5e-6"

# Stage 2: SubspaceMuon (bottom / top / random_svd, helper AdamW at 0.25x muon_lr)
modal run --detach infra/run_modal.py --spawn --gpu A100 --module experiments.adam_to_muon.train \
  --args "--dataset gsm8k --batch-size 16 --seq-len 1024 --train-tokens 20000000 --warmup-steps 20 --weight-decay 0.0 --compile --wandb --opt muon --muon-lr 7e-5 --lr 1.75e-5 --subspace-mode bottom --subspace-fraction 0.5 --subspace-seed 42"

# Stage 1 checkpoint analysis (also supports pure-2D surgical eval on Stage 2 runs via --runs)
modal run infra/run_modal.py --gpu A100 --module experiments.adam_to_muon.analyze_stage1 \
  --args "--data-dir <DATA_DIR> --ckpt-root <SAVE_DIR> --runs <RUN_NAMES>"
```

## Files

- [`train.py`](train.py) — Training, evaluation, and logging pipeline for Stage 1 (AdamW / Split-LR AdamW / Muon) and Stage 2 (`SubspaceMuon`).
- [`subspace_muon.py`](subspace_muon.py) — Fixed-$Q$ one-sided SVD subspace projection wrapper around Newton–Schulz (`NS5`) for 2D hidden layers (blocks complementary directions).
- [`model.py`](model.py) — Model loading and parameter grouping (hidden 2D vs. embeddings/1D).
- [`dataset.py`](dataset.py) & [`dataloader.py`](dataloader.py) — GSM8K and Pile-uncopyrighted tokenization and batching.
- [`evals.py`](evals.py) — Pretraining/downstream validation loss and zero-shot benchmark evaluation (LAMBADA, SciQ, PIQA, ARC-Easy).
- [`analyze_stage1.py`](analyze_stage1.py) & [`analyze_spectra.py`](analyze_spectra.py) — Stage 1 pure-2D post-hoc model grafting (`run_surgical_eval`), diagnostics, and $\Delta W$ singular value spectrum analysis.
- [`adam-to-muon.ipynb`](adam-to-muon.ipynb) — Experiment notebook.
- [`records/`](records/) — Exported run logs.

## Acknowledgements

Thanks to [Modal](https://modal.com) for providing the A100 GPU compute that made all Stage 1 and Stage 2 sweeps and evaluations possible.

## Citation

```bibtex
@article{verma2026whathappenswhenyourunmuononanadamwpretrainedmodel,
  title   = {What Happens When You Run Muon on an AdamW-Pretrained Model},
  author  = {Verma, Akash},
  journal = {akash5100.github.io},
  year    = {2026},
  month   = {December},
  url     = {https://akash5100.github.io/posts/2026-12-14-what_happens_when_you_run_muon_on_an_adamw-pretrained_model/}
}
```
