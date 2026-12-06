# BSNet training development

Development checkout established on 2026-12-07 from vendor revision
`951457652cdc3906a419f17ddf612515b8cc89c1`.

This fork holds changes to the vendor trainer, BSNet models and SDK integration.
The vendor README and original examples remain available. The original
`run_train` is a three-stage, five-epoch-per-stage example with device2 and COCO
paths; it is not our production experiment configuration.

## Repository roles

- `yolov9-dpi`: editable model/trainer and SDK compatibility implementation.
- `tta_yolo_trn`: shared datasets, experiment launch configuration and evaluation.
- `tta_project`: internal design decisions, operating procedures and results.
- Separate vendor reference clone: unchanged source for comparison.

## Local and GPU synchronization

Both checkouts use the same `main` branch, `origin` fork and vendor `upstream`.
Develop and test locally, commit and push to origin, then update an idle GPU
checkout with `git pull --ff-only origin main`. GPU fetch/pull works without
copying a GitHub write credential to the server for this public fork.

Use a separate pinned checkout for training, and record its commit. Do not pull
into an actively running training checkout. Fetch upstream changes deliberately
and review them before integrating them into our fork.

## Initial experiment direction

Use the existing four-class dataset and keep the office RGB review corpus out of
training. Verify actual loss, optimizer steps, checkpoint reload and validation
on a short run before the full basic/transform/optional-pruning sequence.
COCO initialization requires a verified compatible BSNet checkpoint; an ordinary
YOLO checkpoint is not assumed compatible. Epoch budgets and training duration
will be determined from stage-specific measurements.

No model code or training settings were changed by the initial checkout setup.
