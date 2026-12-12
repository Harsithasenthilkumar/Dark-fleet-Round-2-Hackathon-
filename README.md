# Dark Fleet (Hack4Hack ML Challenge, Round 2): AIS ship-behaviour classification

Classify 15,000 test ships (Bay of Bengal) into 18 behaviour labels from AIS ping tracks; trained on 25,000 labelled ships from a different sea (Arabian Sea). Metric: macro-F1. Best public score: **0.3831** (v8); `--final v9` gives the 70/30 variant.

## Pipeline (run order)

All scripts read the competition data from `$DF_DATA` (folder with `train_pings.parquet`, `test_pings.parquet`, `unlabelled_pings.parquet`, `train_labels.csv`, side tables). `notebooks/run_all.ipynb` runs every step in Colab (GPU).
Note: files were uploaded flat. Before running, put the .py files in a folder named src/, and folds.csv and the two blend_*_params.json files in configs/. Or just drop the src/ and configs/ prefixes from the commands below.
| Step | Command | Output |
|---|---|---|
| 1. Features | `python src/build_features.py --out work` | `work/feats_v2_*.parquet`, `work/extra_test.parquet` |
| 2. Folds | frozen in `configs/folds.csv` (`src/make_folds.py` shows how) | 5 folds + 15% holdout (fold -1) |
| 3. GBDT | `python src/gbdt_models.py --data $DF_DATA --folds configs/folds.csv --feats work --out out/out_gbdt --cat_gpu` | LightGBM (5 seeds) + CatBoost |
| 4. Sequence CNN, run 1 | `python src/seq_model.py --data $DF_DATA --folds configs/folds.csv --out out/out_seq_s1 --channels v1 --epochs 30 --seed 0` | |
| 5. Sequence CNN, run 2 | `python src/seq_model.py ... --out out/out_seq_s2 --epochs 35 --seed 2` | |
| 6. Pseudo-label model | `python src/make_unlabelled_gbdt.py --work work` then `python src/seq_pseudo.py --data $DF_DATA --folds configs/folds.csv --out out/out_pl --round1_models out/out_seq_s2 --cache out/out_seq_s2/cache_None.npz --ext work/un_gbdt_folds.npz --epochs 30` | |
| 7. CNN + BiGRU | `python src/seq_model.py ... --out out/out_gru --epochs 35 --seed 11 --arch gru` | |
| 8. Submission | `python src/make_submission.py --models out --work work --final v8 --out submission.csv` | final CSV |

`make_submission.py` was checked to reproduce the uploaded v8 and v9 files exactly (0 differing rows) from the model outputs. Neural-network retraining on a different GPU can change a few predictions.

## Approach

**Features (per ship, about 80, no absolute positions because test is a different sea).** Speed/turn/gap statistics, nav-status shares, draught, satellite vs shore reception, path straightness, implied speed between pings (position jumps), distances to protected zones and ports, registry fields, flag/name-change counts, licences by gear, port calls, and close-pair features (another ship within 0.5 km for at least 1 h, plus that partner's registry type).

**Models.** LightGBM (5 seeds) and CatBoost on the features; a 1D dilated CNN with mean/max/attention pooling on per-ping, location-invariant channels (time gap, speed, turn, nav status, depth/shore/port/zone distance, nearest-ship distance and speed), trained with ping-dropping and chunk-removal augmentation to mimic the sparser test-sea tracks; a CNN+BiGRU variant; and a pseudo-label CNN trained on train plus 12,000 unlabelled test-sea ships with soft targets from a fold-wise CNN+LightGBM teacher (domain adaptation).

**Blend and post-processing.** Log-space weighted blend; per-class logit offsets tuned for macro-F1 on out-of-fold predictions and applied at half strength (full strength over-predicted research_survey in the new sea). Rule: ships that change their reported length mid-track, in reciprocal pairs, are identity_swap (100% precise in train; 58 such ships in test).

**Validation.** Frozen 5-fold StratifiedGroupKFold with meeting ships kept in the same fold, plus an untouched 15% holdout; blend weights and offsets were checked by tuning on half the folds and scoring the other half, and changes were kept only if they won on the holdout (bootstrap).

**What made the difference / findings.** The sequence model with test-sea-style augmentation gave the largest jump (public 0.344 → 0.381). Half-strength offsets fixed the class mix in the new sea (0.377 → 0.383). Data analysis showed hard limits: cargo vs tanker transit and trawling vs research_survey are not separable within a registry type (AUC about 0.5), and for 7 rule-breaking classes only about 20% of ships show the behaviour in their pings.
