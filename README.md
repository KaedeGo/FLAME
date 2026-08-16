# FLAME

**Fairness via Low-rank Adaptation and Missingness Encoding**

Official implementation of the manuscript **“Modelling structured missingness
for fairness-aware clinical risk prediction from electronic health records.”**

FLAME is a two-stage framework for fairness-aware risk prediction from
longitudinal electronic health records (EHRs). It treats clinical missingness as
a structured observation process: recording patterns can carry useful clinical
signal, but they can also reveal sensitive demographic information.

![FLAME architecture](assets/Framework.png)

## Overview

FLAME separates missingness-aware representation learning from fairness
adaptation:

1. **Stage I — structured missingness modelling.** A segment-aware temporal
   encoder represents measured trajectories, while a structured missingness
   encoder represents binary observation masks and monitoring intensity.
   Cross-attention and missingness-guided adaptive fusion combine both streams
   into a patient representation.
2. **Stage II — low-rank adversarial adaptation.** The Stage I backbone is
   frozen and low-rank adapters are optimized with an adversarial information
   bottleneck. This reduces sensitive-attribute information in the learned
   representation while retaining predictive signal.

Sensitive attributes are used during fairness adaptation and evaluation, but
are not predictor inputs at inference time.

### Results reported in the manuscript

- A mask-only model reached 69.53% AUROC on MIMIC-III in-hospital mortality,
  demonstrating that observation patterns contain clinically predictive signal.
- Across MIMIC-III, MIMIC-IV, and eICU, Stage I provided strong discrimination
  and Stage II generally reduced group disparity with limited utility loss.
- On eICU in-hospital mortality, Stage I achieved 83.1% AUROC; Stage II reduced
  Equalised Odds from 4.4% to 3.4%.
- Linear-probe experiments found a 25% reduction in linearly accessible
  sensitive-attribute information after adaptation.

These values describe the manuscript experiments on credentialed clinical
datasets and are not produced by the repository's static checks below.
This release contains FLAME only; implementations of comparison methods are not
distributed in this repository.

## Datasets and prediction tasks

| Dataset | Observation window | Variables | Tasks | Fairness attributes |
| --- | ---: | ---: | --- | --- |
| [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/) | 48 h | 26 | In-hospital mortality, 30-day readmission | Insurance, marital status, race, gender, age |
| [MIMIC-IV v2.2](https://physionet.org/content/mimiciv/2.2/) | 48 h | 25 | In-hospital mortality, 30-day readmission | Insurance, marital status, race, gender, age |
| [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/) | 24 h | 16 | In-hospital mortality, ICU stay >72 h | Race, gender, age |

For MIMIC-III and MIMIC-IV, 30-day readmission is defined as a subsequent
hospital admission occurring strictly after discharge and no more than 30 days
later. Death during the index admission is not labelled as readmission.

The datasets are de-identified but require credentialed PhysioNet access,
completion of the required training, and acceptance of the applicable data use
agreements. Patient-level data cannot be redistributed, so this repository does
not contain raw tables, prepared pickles, checkpoints, or experiment outputs.

## Installation

FLAME requires Python 3.11 or later and PyTorch 2.0 or later. Create the
provided Conda environment:

```bash
conda env create -f environment.yml
conda activate FLAME
```

Alternatively, install the package in an existing environment:

```bash
python -m pip install -e .
```

Verify the installation without clinical data:

```bash
flame-ehr --help
flame-ehr --config configs/experiments/eicu-ihm.yaml --dry-run
```

## Data preparation

Keep all raw and derived clinical data outside the Git working tree. Each
prepared task directory must contain `norm_ts_train.pkl`, `norm_ts_val.pkl`, and
`norm_ts_test.pkl`. Records contain regular and irregular time series,
observation masks, timestamps, labels, and the dataset's sensitive attributes;
the loader validates their shapes and encodings before training.

### MIMIC-III and MIMIC-IV

Follow the dataset-specific cohort pipelines before generating FLAME inputs:

- [MIMIC-III preprocessing](src/flame_ehr/dataset/mimic3/README.md)
- [MIMIC-IV preprocessing](src/flame_ehr/dataset/mimic4/README.md)

For example, after building the benchmark cohort:

```bash
python -m flame_ehr.dataset.mimic3.mimic3models.create_irregular_ts \
  --task ihm \
  --dataset_dir /path/to/mimic3-benchmark \
  --output_dir /path/to/prepared-data/output_mimic3
```

Use `--task readm` for 30-day readmission. The corresponding MIMIC-IV entry
point is `flame_ehr.dataset.mimic4.mimic4models.create_irregular_ts`.

### eICU

The eICU preprocessor creates the mortality and prolonged-stay cohorts together
with the metadata required by the loader:

```bash
python -m flame_ehr.dataset.eicu.preprocess_eicu \
  --raw-dir /path/to/eicu-crd/2.0 \
  --out-root /path/to/prepared-data/output_eicu \
  --tasks ihm los
```

Only load prepared pickle files produced by a trusted preprocessing workflow;
pickle deserialization can execute code.

## Reproducing experiments

Versioned experiment configurations contain the manuscript settings and are
provided for all task and dataset combinations:

```text
configs/experiments/
├── mimic3-ihm.yaml
├── mimic3-readm.yaml
├── mimic4-ihm.yaml
├── mimic4-readm.yaml
├── eicu-ihm.yaml
└── eicu-los.yaml
```

First resolve and inspect a run without reading data or creating output files:

```bash
flame-ehr --config configs/experiments/mimic3-ihm.yaml \
  --data-path /path/to/prepared-data/output_mimic3/ihm \
  --output-dir /path/to/flame-runs \
  --device cuda:0 \
  --dry-run
```

Then remove `--dry-run` to train Stage I followed by Stage II:

```bash
flame-ehr --config configs/experiments/mimic3-ihm.yaml \
  --data-path /path/to/prepared-data/output_mimic3/ihm \
  --output-dir /path/to/flame-runs \
  --device cuda:0
```

Stage I and Stage II checkpoints are selected by validation AUROC. Before
Stage II, the MINE critic is pre-trained for 30 epochs (`mine_epochs: 30`) on
frozen patient and sensitive-attribute representations. The remaining values in
the checked-in YAML files are the default hyperparameters reported in the
manuscript.

Add `--no-lora` to run Stage I only. Use `--resume` to continue from the last
checkpoint, or `--test-only` to evaluate the best checkpoint. An explicit file
can be selected with `--checkpoint-path PATH` in either mode.

Run `flame-ehr --help` for all supported ablations, imputations, and
configuration overrides.

## Evaluation and outputs

FLAME reports predictive utility using AUROC, AUPRC, and F1, and group disparity
using Equalised Odds (EO) and the Error Distribution Disparity Index (EDDI).
Thresholds are selected on the validation set and then fixed for test
evaluation. Each run writes `results.csv`, validation and test summaries,
predictions, embeddings, and stage-specific checkpoints beneath the selected
output directory. Generated clinical artifacts are intentionally excluded from
version control.

## Static checks

The release workflow checks Python formatting, shell syntax, and source
compilation without requiring clinical data:

```bash
python -m pip install -e ".[dev]"
python -m build --wheel
python -m compileall -q src/flame_ehr
bash -n src/flame_ehr/scripts/train.sh
```

## Citation

The manuscript has not yet been assigned a public DOI in this repository. Until
the final publication citation is available, please cite the manuscript and
code as:

```bibtex
@misc{wu2026flame,
  author = {Wu, Feng and Wang, Fuying and Huang, Yanyan and Bae, Kyongtae Ty and Yu, Lequan},
  title = {Modelling Structured Missingness for Fairness-Aware Clinical Risk Prediction from Electronic Health Records},
  year = {2026},
  note = {Manuscript and open-source software},
  url = {https://github.com/KaedeGo/FLAME}
}
```

## License and provenance

FLAME is released under the [MIT License](LICENSE). Portions of the dataset
benchmark tooling are adapted from other MIT-licensed projects; their notices
are preserved in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
