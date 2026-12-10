# Sentiment Analyser

A small FastAPI service that classifies text as **Positive** or **Negative** using a DistilBERT model fine-tuned on SST-2 and further adjusted for sarcasm. The model is stored locally in `sarcasm_corrected_distilbert/` and loads without contacting the internet.

## Requirements

- Python 3.9+
- [Git LFS](https://git-lfs.com), to download the model weights (see below)

## Model weights and Git LFS

> **Important:** the model weights (`sarcasm_corrected_distilbert/model.safetensors`, about 268 MB) are stored with **Git LFS**, not as a normal Git file. Without Git LFS, cloning gives you a small text pointer in place of the real file, and the API fails to load the model.

Install Git LFS once per machine **before cloning**:

```bash
brew install git-lfs   # macOS; for other systems see https://git-lfs.com
git lfs install
```

Then clone as usual. Git LFS downloads the weights automatically.

If you cloned before installing Git LFS, fetch the real weights with:

```bash
git lfs pull
```

To check the weights are present, run `git lfs ls-files`. An `*` after the ID means the real file is downloaded; a `-` means only the pointer is there. The file on disk should be about 268 MB, not a few hundred bytes.

`.gitattributes` tells Git LFS to track every `*.safetensors` and `*.bin` file, so a new or retrained model saved in either format is stored in LFS automatically.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the API

```bash
python main.py
```

The server starts on `http://0.0.0.0:8000`. Interactive API docs are at `http://localhost:8000/docs`.

## Endpoints

### `GET /health`

Returns `{"status": "ok"}` when the server is running.

### `POST /sentiment`

Analyses a batch of 1 to 100 non-empty texts.

Request:

```bash
curl -X POST http://localhost:8000/sentiment \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I loved this film", "Oh great, another Monday"]}'
```

Response:

```json
{
  "results": [
    {
      "text": "I loved this film",
      "sentiment": "Positive",
      "negative_score": 0.0012,
      "positive_score": 0.9988
    }
  ]
}
```

Scores are softmax probabilities and sum to about 1.0. The request is rejected with HTTP 422 if `texts` is empty, holds more than 100 items, or contains a blank string.

## Using the analyser directly

```python
from sentiment_analyser import SentimentAnalyser

analyser = SentimentAnalyser()
print(analyser.analyse("What a fantastic day"))
```

`analyse()` accepts a single string or a list of strings and returns a list of result dictionaries.

## Project layout

| Path | Purpose |
| --- | --- |
| `main.py` | Starts Uvicorn on port 8000 |
| `api.py` | FastAPI app, request/response models and validation |
| `sentiment_analyser.py` | Loads the model and tokenizer and runs inference |
| `sarcasm_corrected_distilbert/` | Stored model weights (Git LFS), config and tokenizer |
| `requirements.txt` | Python dependencies |
| `.gitattributes` | Tells Git LFS to track `*.safetensors` and `*.bin` |

## Notes

- The model loads once at startup and is shared across requests. A lock serialises inference, so requests are processed one at a time.
- If the tokenizer files are missing from the model folder, the analyser takes them from the Hugging Face cache, or downloads them from `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, then saves them beside the model.
