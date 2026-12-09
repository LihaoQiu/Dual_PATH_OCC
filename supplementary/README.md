# DualPathOcc Supplementary Information

Manuscript electronics-4658344  
Lihao Qiu, Jian Chen, Ruihao Wang, Ramu Gautam, Mei Yang, and Yingtao Jiang

Open **DualPathOcc_Supplementary_Information.pdf** for the experimental protocol, parameter-matched encoder comparison, repeated component ablations, objective controls, and distance evaluation. The machine-readable files use the same analysis units and seeds as the PDF.

## Recomputing the tables

Extract this archive and run the following command from its directory with Python 3.10 or later.

```sh
python verify_results.py
```

The script checks file digests and completed job, epoch, and evaluation records against the training log excerpts. It then recomputes each training mIoU, the means and sample standard deviations, the same-seed differences, and the three distance-band results from the supplied confusion matrices. It uses only the Python standard library.

## Contents

| File | Contents |
|---|---|
| `data/training_runs.csv` | Twenty-one configuration-by-seed runs, registered parameter counts, final EMA scores, job IDs, and SHA-256 digests identifying the associated archived weights, metrics, and resolved configurations |
| `data/job_accounting.csv` | Slurm state, exit code, allocated GPU count, UTC timestamps, and original log digests for 24 training stages and one distance replay |
| `data/epoch_records.csv` | All 504 saved training epochs with step counters, learning rates, gradient clipping counts, and measured wall times |
| `training_logs/slurm-*.log` | Original start, saved-epoch, and final evaluation lines from the 24 training stages |
| `data/training_confusion_matrices.json` | Aggregate camera-visible confusion counts for each final EMA model |
| `data/training_summary.json` | Full-precision configuration means, paired contrasts, sample standard deviations, and clipping fractions |
| `data/protocols.json` | Model and training configuration digests, software versions, initialization identifiers, and split digests |
| `data/distance_results.csv` | Per-band scores, model score differences, and voxel support |
| `data/distance_confusion_matrices.json` | Aggregate counts for both distance-analysis checkpoints, by band and over the full grid |
| `data/distance_provenance.json` | Checkpoint identity, inference provenance, input fingerprints, and distance replay job ID |
| `SHA256SUMS.txt` | Digests of the files distributed in this archive |

Matrix rows index ground truth and columns index predictions. The shared class order is embedded in both matrix files. The mIoU averages labels 0 through 16. Free space is label 17 and contributes to confusion counts. Score columns are percentages and contrast columns are percentage points. Summary statistics use a sample standard deviation with divisor n − 1. The mean training objective in the epoch records is in the units of that run's loss definition.

The evidence files contain aggregate results and identifiers for existing model artifacts. Repeating the training or generating predictions requires access to the corresponding model implementations, weights, and dataset.
