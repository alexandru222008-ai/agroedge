# Dataset setup and quality-control guide

AgroEdge cannot train or support scientific claims until a real, legally usable image dataset is supplied.

## 1. Choose and document a dataset
For every dataset, record its name, authors/provider, stable URL, version, access date, license, permitted research use, and required citation in [REFERENCES.md](REFERENCES.md). Check whether redistribution is allowed before copying images into this repository. Keep restricted data local.

## 2. Folder layout
Place images locally (the `data/` directory is gitignored):

```text
data/
  images/
    healthy/
      image_001.jpg
    disease_class_a/
      image_002.jpg
```

Use one folder per label. Labels should be clear and consistently spelled. Do not mix different crops or disease labels unless the research question explicitly includes them.

## 3. Quality checks
- Remove corrupt files and exact duplicates.
- Check class counts and inspect a sample from every class.
- Confirm labels against the dataset's documentation; do not relabel based only on a model prediction.
- Prefer splitting by plant, plot, collection session, or source when metadata allows. A random image split can leak near-duplicates between sets.
- Keep the test set untouched until model selection is complete.

## 4. Generate the manifest
Run:

```bash
python -m agroedge.prepare_data --input data/images --output data/splits --seed 42
```

Review `data/splits/manifest.json`, confirm every class appears in each split, and record the split counts and seed in the logbook.

## 5. Local validation
A public dataset result does not establish performance on Moldovan farms. Collect a separate local sample only with permission, record crop/variety and capture conditions, and obtain independent expert labels. Report this as a separate external validation set; do not silently mix it into training.
