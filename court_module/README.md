# Original 12-point court study

This preserves the original from-scratch court detection work alongside the
team's integrated application. It is a research component, not a second web
backend. Its own geometry helpers use a different point schema from root
`src/court/`; keep the two label formats/checkpoints separate.

## Supplied data and model

- `dataset/images/` is intentionally omitted from the runtime submission. All
  100 training images were moved to the external cleanup backup at the owner's
  request. Before archival, all were readable with no exact/identical-pixel duplicates.
- `dataset/annotations.json`: 100 image records and the manually reviewed
  keypoints; 90 records currently satisfy the training usability checks.
  Ten records need further annotation review. No image was discarded.
- `dataset/consolidation.json`: original consolidation provenance.
- `outputs/courts100_run01/last.pt`: original trained study checkpoint.
- `court_learning.py` and `src/court/`: annotation, training and prediction tools.

All records are assigned to **train**, with no validation/test set. The stored
court/view IDs are user/source identifiers; a count of 100 does not verify 100
independent physical courts. Do not report training loss as unseen-court accuracy.
Original absolute source paths are provenance. Restore the image folder from
the backup to use the relative `images/` paths for training or label review.

The point order is `DL-B0, DR-B0, DL-B1, DR-B1, DL-SS0, DR-SS0, DL-SS1,
DR-SS1, NL-TOP, NR-TOP, C-SS0, C-SS1`. B0 is nearest the camera; left/right
are viewed from B0 towards the net. The two net-top points are elevated and
excluded from fitting the court floor. See [annotation/training guide](TRAINING_GUIDE.md).

## Use from the project root

With the root Python environment active:

```powershell
python court_module/court_learning.py status
# Restore dataset/images from the backup before opening the labeler:
python court_module/court_learning.py label --all-frames
```

Ordinary website inference uses selected weights from root `models/` and does
not read this dataset. For any future retraining/label review, restore the
images and keep them with the JSON. Annotation status alone does not check
that the omitted image files exist.

## Isolated tests

The study and integrated application both historically use `src.court` as their
import path. Run the study in a **separate process from its directory**:

```powershell
cd court_module
..\.venv\Scripts\python.exe -m pytest tests -q
cd ..
```

The normal root `python -m pytest tests` covers the integrated application.
