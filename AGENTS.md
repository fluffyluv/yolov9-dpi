# Development rules

- This fork is the editable BSNet/DDesigner training implementation. Preserve
  upstream attribution and license. `origin` is fluffyluv/yolov9-dpi;
  `upstream` is Deeper-I/yolov9-dpi.
- Keep the separate vendor reference checkout unchanged. Make implementation
  changes here, with focused tests and commits.
- Common dataset preparation, experiment orchestration and model-independent
  evaluation belong in the sibling `tta_yolo_trn` repository. Internal operating
  documentation belongs in `tta_project`.
- Preserve class order: 0 person, 1 banner, 2 chair, 3 table_leg.
- Keep datasets, checkpoints, caches, environments, credentials and training
  outputs outside Git. Never modify source datasets in place.
- Record code revision, environment/SDK version, dataset version, initial weights,
  seed, stage and arguments for each experiment. A partial checkpoint load must
  not be described as full pretrained initialization.
- Do not update a checkout while training is running from it. Use a pinned
  checkout for long runs. Preserve other users' processes and environments.
- Test on small inputs before a long run. Training does not establish successful
  NPU compilation or hardware performance.
