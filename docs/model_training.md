# Training

The portable reference trainer accepts the VitalDB training and calibration-free test subsets. Save new runs separately from the frozen files.

```bash
python training/train_pulsedb_reference_model.py \
  --train "$PULSEDB_DIR/VitalDB_Train_Subset.mat" \
  --test "$PULSEDB_DIR/VitalDB_CalFree_Test_Subset.mat" \
  --targets SBP DBP --seed 6 --epochs 100 --lr 1e-6 --batch-size 32 \
  --outdir "$PULSEDB_DIR/new-training"
```

Each single-channel estimator has 3,844,417 parameters. The reported training set contained 465,480 segments from 1,293 people. The objective is MSE with Adam, betas 0.9 and 0.999 and no weight decay. The final test evaluation follows training.

The standalone trainer and three distinct Kaggle code revisions share these settings. The reviewed notebooks save history with optimizer state. The standalone saver omits history. The exact producing revision remains unresolved. The original checkpoint hashes define the study estimator. A new run can have different weights, even with the same seed. Treat a retrained estimator as a separate experiment and keep frozen hash checks intact.

Both locally verified files contain 100 history entries and epoch 100. Their configurations report 465,480 training records, seed 6, learning rate 1e-6, batch size 32 and mixed precision disabled. These fields are consistent with the reviewed notebook savers. The standalone saver would not produce this exact structure without a change. Both checkpoint hashes in the archived training ZIP match. The export format is compatible with Kaggle revision (2) or identical code. This does not establish the entire training history.
