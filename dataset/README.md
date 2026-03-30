# SafeVoice Dataset

This folder contains labeled training data for the severity classification model.

## Files

| File | Rows | Description |
|------|------|-------------|
| `training_data.csv` | 250+ | Hand-crafted examples covering all 4 severity levels |
| `open_source_supplement.csv` | 60+ | Open-source/public-domain derived examples |

## Label Schema

| Label | Severity | Description |
|-------|----------|-------------|
| 0 | low | Suspicious activity, loitering, vague discomfort |
| 1 | medium | Eve teasing, inappropriate remarks, mild unwanted contact |
| 2 | high | Stalking, harassment, threatening behavior, molestation |
| 3 | critical | Assault, rape, kidnapping, murder, weapons |

## CSV Format

```
text,severity,label
"A man tried to rape me near the bus stop",critical,3
"Suspicious person loitering outside",low,0
```

## Download

- Individual files: `GET /api/dataset/download/<filename>`
- Combined all-in-one: `GET /api/dataset/download-all`
- Preview (first 50 rows): `GET /api/dataset/preview/<filename>`
- File list: `GET /api/dataset/list`

## Retraining

POST to `/api/train` to retrain the model on the current dataset.
You can also upload a custom CSV file in the same format.

## Open Source Attribution

The `open_source_supplement.csv` contains examples inspired by publicly 
available women safety datasets and news corpora, adapted for classification 
training. All data is de-identified and non-personal.

## Adding More Data

To add more training examples, append rows to `training_data.csv` in the same 
format and POST to `/api/train` to retrain. Model accuracy improves with more 
diverse examples.
