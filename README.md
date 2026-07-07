---
title: Product Attribute Extraction
emoji: 👗
colorFrom: pink
colorTo: purple
sdk: docker
pinned: false
---

# Product Attribute Extraction

Converts unstructured product (fashion/apparel) descriptions into structured
attributes — Silhouette, Fabric, Neckline, Sleeve, Length, Embellishment,
Color, Category — via a hybrid rules + machine-learning pipeline, served
through a `POST /extract` FastAPI endpoint.

```
Floor length chiffon bridesmaid dress with pleated bodice        {
and V neckline available in sage and dusty blue          --->      "fabric": ["chiffon"],
                                                                     "neckline": ["v neckline"],
                                                                     "length": ["floor length"],
                                                                     "embellishment": ["pleated"],
                                                                     "color": ["sage", "dusty blue"],
                                                                     "category": ["bridesmaid dress"]
                                                                   }
```

## 1. Project layout

```
attr_extract/
├── data/
│   ├── build_dataset.py   # generates the 61-row labeled dataset
│   └── dataset.json       # the labeled dataset itself
├── src/
│   ├── lexicon.py          # controlled vocabulary per attribute (also the ML label space)
│   ├── rules_extractor.py  # deterministic lexicon-matching extractor
│   ├── train.py            # trains one multi-label classifier per attribute
│   ├── predict.py          # ensembles rules + ML at inference time
│   ├── evaluate.py         # train/test split, accuracy + F1 per attribute
│   └── api.py               # FastAPI app: POST /extract
├── tests/
│   └── test_api.py
├── demo.sh                  # end-to-end script for the demo recording
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
└── README.md
```

## 2. Approach

### 2.1 Why a hybrid rules + ML pipeline (not pure ML)

With only ~60 labeled examples, a purely learned model has very little signal
per label — several attribute values (e.g. "cathedral train", "cowl neck")
appear only once or twice in the training data. A pure deep-learning or
even a pure classical-ML approach would overfit badly and generalize poorly.

Instead the pipeline combines two complementary components:

1. **Rules extractor** (`rules_extractor.py`) — matches known surface forms
   from a controlled vocabulary (`lexicon.py`) directly in the lowercased
   text. High precision, zero training data needed, fully explainable
   (every prediction can be traced to the literal phrase that triggered it).
   Weak point: only catches phrasing it already knows about.

2. **ML classifier** (`train.py`) — for each attribute type, TF-IDF
   (character n-grams, 2-5) features feed a `OneVsRestClassifier` of
   `LogisticRegression`, trained per-label as an independent binary
   classifier and combined into a multi-label prediction. Character
   n-grams (rather than word n-grams) were chosen deliberately: they share
   sub-word signal across morphological variants ("embroidered" /
   "embroidery", "off-shoulder" / "off shoulder") without needing a
   stemmer, which matters a lot with so little training data.
   Strong point: can generalize to paraphrases the lexicon doesn't cover.
   Weak point: with 49 training rows, some rare labels are still
   under-learned and it can hallucinate labels that correlate with other
   words in the training set (see Failure Cases below).

3. **Ensemble** (`predict.py`) — for each attribute, start from the rules'
   output (trusted, high-precision) and union in any *additional* labels
   the ML model predicts that the rules missed. This is a deliberate
   precision-first, recall-boosting design: rules rarely produce false
   positives (they require an exact phrase match), so they're taken as
   ground truth when they fire; the ML model is only asked to catch what
   rules missed.

This mirrors how such systems are usually productionized in practice: start
with rules/lexicons for immediate, explainable coverage, and let the model
layer pick up the paraphrases and edge cases as more real data accumulates.

### 2.2 Multi-label design

Every attribute is modeled as a **list**, not a single value, because real
descriptions frequently carry more than one value per attribute — two
colors ("sage and dusty blue"), or multiple embellishments ("corset,
beaded, appliques"). An empty list means the attribute wasn't mentioned at
all (not every description mentions every attribute, matching real catalog
data).

### 2.3 Label space

The label space for every attribute (used both by the rules and to define
the classes the ML model can predict) is the fixed controlled vocabulary in
`lexicon.py`. This keeps the system closed-vocabulary, which is intentional
for a v1: it makes rules and ML directly comparable, keeps outputs
consistent for downstream systems (e.g. faceted search filters), and avoids
a generative model inventing attribute values that don't exist in the
catalog's taxonomy. Extending the vocabulary is a matter of adding entries
to `lexicon.py` and re-running `build_dataset.py` / `train.py`.

## 3. Dataset

`data/dataset.json` contains **61 labeled product descriptions** (the 10
examples given in the assignment, plus 51 additional descriptions spanning
bridesmaid, prom, wedding, cocktail, evening, quinceanera, maternity, and
everyday dresses). Each record has the raw text plus a `labels` dict with
one list per attribute type. Regenerate it any time with:

```bash
cd data && python3 build_dataset.py
```

## 4. Training the model

```bash
cd src && python3 train.py
```

This fits one `TfidfVectorizer` (shared across attributes) and one
`OneVsRestClassifier(LogisticRegression)` per attribute type, then saves
everything to `src/model.joblib`.

## 5. Running the API

```bash
pip install -r requirements.txt
cd src && uvicorn api:app --reload --port 8000
```

Interactive docs at `http://localhost:8000/docs`.

**Request**

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Lace mermaid wedding dress with long sleeves and scalloped hem"}'
```

**Response**

```json
{
  "text": "Lace mermaid wedding dress with long sleeves and scalloped hem",
  "attributes": {
    "silhouette": ["mermaid"],
    "fabric": ["lace"],
    "neckline": [],
    "sleeve": ["long sleeves"],
    "length": [],
    "embellishment": ["scalloped hem"],
    "category": ["wedding dress"],
    "color": []
  },
  "mode": "ensemble"
}
```

An optional `"mode"` field (`"ensemble"` | `"ml"` | `"rules"`) lets you
compare the three extraction strategies directly against each other.

## 6. Docker deployment

A `Dockerfile` and `docker-compose.yml` are included. The model is trained
**at image build time** (dataset build + `train.py` both run during
`docker build`), so the container starts ready to serve — no training step
needed at runtime.

```bash
# Build and run with plain Docker
docker build -t product-attribute-extraction .
docker run -p 8000:8000 product-attribute-extraction

# Or with docker-compose
docker compose up --build
```

Then hit it the same way as running locally:

```bash
curl -X POST http://localhost:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Lace mermaid wedding dress with long sleeves and scalloped hem"}'
```

A container `HEALTHCHECK` polls `GET /health` every 30s so orchestrators
(Docker Swarm, ECS, Kubernetes liveness probes, etc.) can detect a stuck
container automatically.

To retrain against an updated `data/dataset.json` after editing it, just
`docker build` again (or add a bind mount over `/app/data` plus a
`docker exec ... python3 train.py` if you want to retrain without a full
rebuild).

## 7. Evaluation

```bash
cd src && python3 evaluate.py
```

This does an 80/20 train/test split (49 train / 12 test, seeded for
reproducibility) and reports, per attribute and overall: exact-set accuracy
(strict — the whole predicted label set must match), micro-precision/
recall/F1 (pooled over every individual label prediction), and macro-F1
(averaged per label, surfaces rare-label performance). Full numbers land in
`src/eval_results.json`; headline results:

| Variant     | Overall micro-F1 | Notes |
|-------------|------------------|-------|
| Rules only  | **0.978**        | Near-perfect because the dataset's phrasing closely follows the lexicon it was labeled with — see caveat below. |
| ML only     | 0.656            | Trained on 49 rows only; several rare labels (e.g. specific colors, "cathedral train") don't have enough examples to learn reliably. |
| Ensemble    | 0.880            | Recall pinned at ~0.99 (rules' recall floor), precision pulled down slightly by ML false positives (e.g. predicting an extra `category` label not actually present). |

**Important caveat on the rules-only number:** the dataset was constructed
by matching text against the same lexicon the rules extractor uses, so a
0.978 rules score is expected and does **not** demonstrate generalization
to phrasing outside the lexicon — it demonstrates the rules correctly
implement the lexicon. The ML and ensemble numbers are the more honest
signal of how the system behaves on paraphrases the lexicon doesn't
literally contain (see the "burgundy velvet gown ... plunging v neckline"
example in the demo, which is not in the training set and still extracts
correctly via the ensemble).

## 8. Common failure cases

1. **Unseen phrasing with no lexicon anchor.** If a description uses a
   synonym absent from both the lexicon and anything resembling the
   training vocabulary (e.g. "trumpet skirt" instead of "mermaid"), neither
   rules nor ML will catch it. Fix: extend `lexicon.py`.

2. **Spurious ML labels correlated with other words.** With only 49
   training rows, the per-attribute classifiers sometimes latch onto
   spurious correlations — e.g. the `category` model occasionally predicts
   both `"gown"` and `"wedding dress"` for a description that is only a
   generic gown, because "gown" co-occurs with "wedding dress" often enough
   in training. This is the main source of the ensemble's precision drop
   versus rules-only.

3. **Overlapping/ambiguous attribute boundaries.** Some phrases straddle
   two attribute types by design of English fashion copy — e.g.
   "strapless" is encoded here under `sleeve` (absence of sleeve) but a
   reasonable taxonomy could put it under `neckline` instead. Any hybrid
   attribute needs a documented convention or it will look "wrong" against
   a different labeling choice made by a human annotator.

4. **Compound colors / substring collisions.** Naive substring matching
   would match "blue" inside "dusty blue" as a separate, wrong hit. This is
   handled by checking compound color phrases before their single-word
   substrings (see `COLOR_VOCAB` ordering in `lexicon.py`), but any new
   compound color added out of order would reintroduce the bug — a good
   candidate for a unit test if the vocabulary keeps growing.

5. **Small-dataset variance in evaluation itself.** With only 12 test rows,
   a single train/test split has high variance — flipping the random seed
   can move micro-F1 by several points. The headline numbers above should
   be read as directional, not as tight statistical estimates; growing the
   labeled dataset is the highest-leverage next step for trustworthy
   metrics.

## 9. Tests

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -v
```

## 10. Demo recording

`demo.sh` runs the whole pipeline end-to-end (build dataset → train → 
evaluate → start API → call `/extract` on a brand-new description) and is
meant to be the script for the short demo recording deliverable — run it in
a terminal while screen-recording (e.g. OBS, or `asciinema rec`).

## 11. Possible extensions

- Grow the labeled dataset well past 61 rows (ideally 500+) so the ML
  model can be trusted on its own without the rules crutch.
- Swap `LogisticRegression` for a fine-tuned small transformer (e.g.
  DistilBERT) once there's enough data to justify it — the current TF-IDF
  approach was chosen specifically because it doesn't overfit as badly at
  this data scale.
- Add an "open vocabulary" mode using an LLM (e.g. Gemini/Claude) as a
  fallback extractor for out-of-lexicon phrasing, with the rules/ML output
  used to validate/normalize its response against the controlled
  vocabulary.
