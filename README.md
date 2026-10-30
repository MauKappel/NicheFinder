# NicheFinder

NicheFinder trains and evaluates multiple-instance learning (MIL) models on
uterine ultrasound examinations.

## Running an AGP-MIL experiment

```bash
python -m nichefinder \
  --models agpmil \
  --encoder efficientnet \
  -d data/ \
  -e scar.xlsx \
  --depth-loss-weight 0.1 \
  --learning-rate 0.0001
```

### Parameters

| Parameter | Meaning |
| --- | --- |
| `--models agpmil` | Train the attention Gaussian-process MIL model. |
| `--encoder efficientnet` | Use EfficientNet V2-S to encode individual ultrasound images. |
| `-d data/` | Intended location of the HDF5 ultrasound data. See the path note below. |
| `-e scar.xlsx` | Clinical-label workbook. |
| `--depth-loss-weight 0.1` | Weight the auxiliary depth-regression loss by `0.1`. |
| `--learning-rate 0.0001` | Set the initial AdamW learning rate to `1e-4`. |

Training output is written to `runs_new/` by default. Use
`--checkpoint-root PATH` to choose another location.

## Inputs

The input data consists of ultrasound examinations stored as `.hdf5` files,
the `scar.xlsx` workbook, and the measurement CSV files used to associate image
paths with scale and depth values.


Use the built-in help to see all available options:

```bash
python -m nichefinder --help
```

## Acknowledgements

Thanks to the creators of
[boba-and-beer/medical_imaging](https://github.com/boba-and-beer/medical_imaging)
