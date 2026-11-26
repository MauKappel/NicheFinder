# NicheFinder

NicheFinder trains and evaluates multiple-instance learning (MIL) models on
unannotated uterine ultrasound examinations. Each examination is treated as a bag of
ultrasound images; an instance encoder extracts image features and an MIL model
aggregates them to make an examination-level prediction. The training workflow
uses patient-grouped cross-validation to keep a patient's examinations together.

![NicheFinder overview](overview.png)


## Repository layout

- `nichefinder/` contains the CLI, dataset, model, training, evaluation, and
  visualization code.
- `nichefinder/models.py` and `nichefinder/workflows.py` define the MIL model
  implementations and cross-validation workflow.
- `identifyMeasurments.py` scans ultrasound files and exports measurement
  metadata to CSV.
- `saveImages.py` contains a separate image-export utility.

## Requirements and environment

Install the requirements with:

```bash
pip install -r requirements.txt
```

## Data setup

The training workflow expects:

1. Ultrasound examination files in HDF5 (`.hdf5`) format. Files must contain
   the patient and examination-date metadata consumed by the dataset loader,
   along with the ultrasound image data.
2. A clinical Excel workbook supplied with `--excel`. The loader reads the
   `Complete_final` worksheet and expects the patient, operation-date, and
   pre-/post-operation niche-depth columns used by the dataset code.
3. Primary and healthy measurement CSVs. The primary table includes at least
   `FilePath` and `Scale`; the healthy table includes `FilePath`. The healthy
   CSV is read with a semicolon delimiter.

**Important:** data discovery is currently tied to paths in
`nichefinder/cli.py`. In particular, the measurement CSV locations, HDF5 search
root, and source-to-storage path mapping are hard-coded for the original
environment. Although `-d`/`--data_dir` is accepted, it currently does not
control that discovery. Update those paths in the code for your environment
before running experiments, and ensure the workbook paths and measurement
`FilePath` values resolve to the same HDF5 files.

The clinical workbook and ultrasound data are not included in this repository.
Use only data you are authorized to process, and do not commit clinical or
patient-identifying data, derived exports, or experiment outputs.

## Run an experiment

This example runs AGP-MIL with an EfficientNet instance encoder, depth
regression supervision, threshold-based classification, fold-level class
balancing, and a batch size of four:

```bash
python -m nichefinder \
  --models mean \
  --encoder efficientnet \
  -e scar.xlsx \
  --depth-loss-weight 0.1 \
  --learning-rate 0.0001 \
  --classify-by-depth-threshold \
  --balance-train-classes-fold \
  --hard-sample-gamma 2.0 \
  --batch-size 4
```

By default, the CLI selects CUDA when available and
otherwise uses CPU. Override this with `-f`/`--device`, for example
`--device cpu`.

The default class target is pre-/post-operation timepoint. The optional
`--classify-by-depth-threshold` mode uses the configured depth threshold, in
millimetres: post-operation exams are negative only when niche depth is finite
and at or below the threshold. Exams with missing, non-numeric, non-finite, or
above-threshold post-operation depth are excluded; pre-operation examinations
are positive.

The weights are reported in the log and saved in each fold's
`class_weighting.json`. Equal class counts produce unit weights. If either class
is absent, unit weights are used and the loader reports this. With diffusion
balancing, weights are updated when synthetic training exams are added. To use
class weighting with ordinary BCE, also pass `--hard-sample-gamma 0`.

### Common options

| Option | Description |
| --- | --- |
| `--models NAME[,NAME...]` | Select one or more model names. Implementations include `agpmil`, `abmil`, `clam_sb`, `transformerabmil`, `mean`, and `max`. |
| `--encoder efficientnet\|dinov3` | Choose the image/instance encoder. |
| `-e`, `--excel FILE` | Path to the clinical Excel workbook. |
| `-d`, `--data_dir DIR` | Accepted by the CLI, but currently does not override the hard-coded image discovery paths. |
| `-f`, `--device DEVICE` | Device such as `cuda` or `cpu`; defaults to CUDA when available. |
| `--checkpoint-root DIR` | Output root for checkpoints, metrics, and visualizations; defaults to `runs_new/`. |
| `--learning-rate FLOAT` | Initial AdamW learning rate; defaults to `0.0001`. |
| `--min-learning-rate FLOAT` | Minimum learning rate for cosine annealing; defaults to `0`. |
| `--batch-size INT` | Training and evaluation batch size; defaults to `8`. |
| `--depth-loss-weight FLOAT` | Weight of the auxiliary depth-regression loss; `0` disables it. |
| `--classify-by-depth-threshold` | Enable depth-threshold classification. |
| `--excel-filter-missing strict\|depth-threshold\|depth-threshold-required` | Exclude missing values (default `strict`), use depth only for missing values, or always use depth while requiring a non-missing Excel value. |
| `--depth-classification-threshold FLOAT` | Post-operation depth threshold in millimetres; defaults to `2.0`. |
| `--balance-train-classes-fold` | Downsample each training fold once to balance its classification classes. |
| `--hard-sample-gamma FLOAT` | Focal-style hard-sample weighting for binary classification; `0` recovers BCE. |
`--enable-diffusion-balancing`, and applies when real and synthetic bags of the same class occur within a gradient-accumulation window. |

For Mean-pooling, same-patient contrastive instance selection uses the signed
leave-one-out bag-logit impact instead of learned attention weights. Models
with learned attention continue using their attention scores.

Use `python -m nichefinder --help` for the complete option list, including
contrastive learning,
Grad-CAM output, and optional diffusion-based balancing.

## Results

Use `--checkpoint-root PATH` to choose a output directory.

## Acknowledgements

Thanks to the creators of
[boba-and-beer/medical_imaging](https://github.com/boba-and-beer/medical_imaging).
