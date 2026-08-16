# FLAME Data Preprocessing for MIMIC-III

Run these commands from the repository root after installing `flame-ehr`.
MIMIC-III access is restricted; keep all raw and derived patient data outside
Git. The example uses explicit paths so it does not depend on the current
working directory:

```bash
export MIMIC3_RAW=/path/to/mimiciii
export MIMIC3_BENCHMARK=/path/to/mimic3-benchmark
export FLAME_DATA_ROOT=/path/to/prepared-data
```

1.

```bash
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.extract_subjects \
  --mimic3_path "$MIMIC3_RAW" \
  --output_path "$MIMIC3_BENCHMARK/root"
```

2.

```bash
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.validate_events \
  --subjects_root_path "$MIMIC3_BENCHMARK/root"
```

3.

```bash
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.extract_episodes_from_subjects \
  --subjects_root_path "$MIMIC3_BENCHMARK/root"
```

4.

```bash
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.split_train_and_test \
  --subjects_root_path "$MIMIC3_BENCHMARK/root"
```

5.

```bash
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.create_in_hospital_mortality \
  --root_path "$MIMIC3_BENCHMARK/root" \
  --output_path "$MIMIC3_BENCHMARK/ihm"
python -m flame_ehr.dataset.mimic3.mimic3benchmark.scripts.create_readmission_30d \
  --root_path "$MIMIC3_BENCHMARK/root" \
  --output_path "$MIMIC3_BENCHMARK/readm"
```

6.

```bash
python -m flame_ehr.dataset.mimic3.mimic3models.split_train_val \
  --dataset_dir "$MIMIC3_BENCHMARK/ihm" \
  --subjects_root_path "$MIMIC3_BENCHMARK/root"
python -m flame_ehr.dataset.mimic3.mimic3models.split_train_val \
  --dataset_dir "$MIMIC3_BENCHMARK/readm" \
  --subjects_root_path "$MIMIC3_BENCHMARK/root"
```

The subject-level 70/10/20 split is generated deterministically with random
state 42. Subject identifiers stay in the authorized local benchmark and are
not distributed as package resources.

7.

```bash
python -m flame_ehr.dataset.mimic3.mimic3models.create_irregular_ts \
  --task ihm \
  --dataset_dir "$MIMIC3_BENCHMARK" \
  --output_dir "$FLAME_DATA_ROOT/output_mimic3"
python -m flame_ehr.dataset.mimic3.mimic3models.create_irregular_ts \
  --task readm \
  --dataset_dir "$MIMIC3_BENCHMARK" \
  --output_dir "$FLAME_DATA_ROOT/output_mimic3"
```

The final files are written under
`$FLAME_DATA_ROOT/output_mimic3/{ihm,readm}/`. The training loader validates the
generated record fields, tensor shapes, and sensitive-attribute encodings before
training.
