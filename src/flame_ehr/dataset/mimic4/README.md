# FLAME Data Preprocessing for MIMIC-IV

We follow MIMIC III benchmark to create this benchmark for MIMIC IV.

Run these commands from the repository root after installing `flame-ehr`.
MIMIC-IV access is restricted; keep all raw and derived patient data outside
Git:

```bash
export MIMIC4_TABLES=/path/to/mimiciv/2.2/tables
export MIMIC4_BENCHMARK=/path/to/mimic4-benchmark
export FLAME_DATA_ROOT=/path/to/prepared-data
```

1. Before starting, we uncompress all csv files in `hosp` and `icu`, and move them into one folder `tables`.

2. The following command takes MIMIC-IV CSVs, generates one directory per
`SUBJECT_ID`, and writes ICU-stay information and events. This step may take
around an hour.
```bash
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.extract_subjects \
  --mimic4_path "$MIMIC4_TABLES" \
  --output_path "$MIMIC4_BENCHMARK/root"
```

The output will be:

```
START:
        stay_ids: 73181
        hadm_ids: 66239
        subject_ids: 50920
REMOVE ICU TRANSFERS:
        stay_ids: 67858
        hadm_ids: 61942
        subject_ids: 48250
REMOVE MULTIPLE STAYS PER ADMIT:
        stay_ids: 56908
        hadm_ids: 56908
        subject_ids: 45127
REMOVE PATIENTS AGE < 18:
        stay_ids: 56908
        hadm_ids: 56908
        subject_ids: 45127
```

3. The following command attempts to fix some issues (ICU stay ID is missing) and removes the events that have missing information. About 80% of events remain after removing all suspicious rows.

```bash
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.validate_events \
  --subjects_root_path "$MIMIC4_BENCHMARK/root"
```

The output will be:

```
n_events: 308609511
empty_hadm: 17833104
no_hadm_in_stay: 51574120
no_icustay: 19964949
recovered: 19964949
could_not_recover: 0
icustay_missing_in_stays: 8109819
```

4. The next command breaks per-subject data into ICU-stay episodes. Time-series
events are stored in `{SUBJECT_ID}/episode{#}_timeseries.csv`, while demographic
attributes, mortality, and length of stay are stored in
`{SUBJECT_ID}/episode{#}.csv`. The ITEMID and clinical-predictor mappings are
package resources.

```bash
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.extract_episodes_from_subjects \
  --subjects_root_path "$MIMIC4_BENCHMARK/root"
```

5.

```bash
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.split_train_and_test \
  --subjects_root_path "$MIMIC4_BENCHMARK/root"
```

6.

```bash
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.create_in_hospital_mortality \
  --root_path "$MIMIC4_BENCHMARK/root" \
  --output_path "$MIMIC4_BENCHMARK/ihm"
python -m flame_ehr.dataset.mimic4.mimic4benchmark.scripts.create_readmission_30d \
  --root_path "$MIMIC4_BENCHMARK/root" \
  --output_path "$MIMIC4_BENCHMARK/readm"
```

7.

```bash
python -m flame_ehr.dataset.mimic4.mimic4models.split_train_val \
  --dataset_dir "$MIMIC4_BENCHMARK/ihm" \
  --subjects_root_path "$MIMIC4_BENCHMARK/root"
python -m flame_ehr.dataset.mimic4.mimic4models.split_train_val \
  --dataset_dir "$MIMIC4_BENCHMARK/readm" \
  --subjects_root_path "$MIMIC4_BENCHMARK/root"
```

The subject-level 70/10/20 split is generated deterministically with random
state 42. Subject identifiers stay in the authorized local benchmark and are
not distributed as package resources.

8. Preprocess csvs into pickle

```bash
python -m flame_ehr.dataset.mimic4.mimic4models.create_irregular_ts \
  --task ihm \
  --dataset_dir "$MIMIC4_BENCHMARK" \
  --output_dir "$FLAME_DATA_ROOT/output_mimic4"
python -m flame_ehr.dataset.mimic4.mimic4models.create_irregular_ts \
  --task readm \
  --dataset_dir "$MIMIC4_BENCHMARK" \
  --output_dir "$FLAME_DATA_ROOT/output_mimic4"
```

The final files are written under
`$FLAME_DATA_ROOT/output_mimic4/{ihm,readm}/`. The training loader validates the
generated record fields, tensor shapes, and sensitive-attribute encodings before
training.
