# Competition notes

Source pages:

- [Overview](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/overview)
- [Data](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/data)
- [Rules](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track/rules)
- [Official challenge site](https://openaiotlab.github.io/CUHK-X-Challenge/)

Checked on 2026-08-17.

## Task and metric

- Answer every multiple-choice question in the test CSV.
- Sources: HAU and HARn; train/test subjects are disjoint.
- HAU categories: `single`, `multi`, `combination`, `sequence`, `emotion`.
- HARn categories: `single`, `object_interaction`.
- Metric: overall exact-match accuracy, equally averaged over questions.
- `multi`: chosen-letter set must match; ordering is ignored and partial credit is zero.
- `sequence`: letters must match the chronological order exactly.
- Final ranking uses the private leaderboard.

## Key dates and limits

- Opened: June 18, 2026.
- Submission deadline / leaderboard freeze: September 15, 2026.
- Selection Stage: September 16-30, 2026.
- UbiComp finals: October 11, 2026, Shanghai.
- Maximum team size: 3.
- Maximum submissions: 5 per day.
- Up to 2 final submissions may be selected.

## Reproducibility and integrity

- No test-answer training or manual labeling of test questions.
- Large VLMs, pretrained weights, and external APIs are permitted, subject to the rules' accessibility and licensing conditions.
- Top private-leaderboard teams face a live inference run and organizer reproduction.
- A verification accuracy gap greater than 10% can cause disqualification.
- Potential winners must provide training/inference code, documentation, environment details, a checkpoint, and an entry script.

## Data and licensing

- Dataset use is non-commercial and restricted to competition, academic, research, and educational purposes.
- Dataset redistribution is prohibited.
- Keep the local dataset out of Git; `.gitignore` already excludes `data/`.
- Winning code must be licensable under Apache-2.0, subject to the rule exceptions for identified third-party models/data.

## Administrative steps the participant must complete

1. Sign in to Kaggle and explicitly accept the competition rules.
2. Register on the official challenge site.
3. Ensure the official registration team name exactly matches the Kaggle team name.
4. Accept the gated Hugging Face dataset terms if that download mirror is used.

