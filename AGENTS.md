# AGENTS.md

Guidance for AI coding agents working in this repository.

## Overview

A FastAPI service that wraps a locally stored DistilBERT sequence-classification model (`sarcasm_corrected_distilbert/`) to return Positive/Negative sentiment with probability scores.

- `main.py`: entry point; runs `uvicorn.run("api:app", host="0.0.0.0", port=8000)`.
- `api.py`: FastAPI app. Creates one `SentimentAnalyser` in the `lifespan` handler and stores it on `app.state.analyser`. Endpoints: `GET /health`, `POST /sentiment`.
- `sentiment_analyser.py`: `SentimentAnalyser` class. Loads the model with `local_files_only=True`, runs batched inference under a `threading.Lock` and `torch.inference_mode()`.

## Commands

```bash
pip install -r requirements.txt   # install dependencies
python main.py                    # run the API on port 8000
```

There is no test suite yet. To check a change by hand, start the server and call:

```bash
curl -X POST http://localhost:8000/sentiment -H "Content-Type: application/json" -d '{"texts": ["I loved it"]}'
```

## Conventions

- Imports are flat (`from sentiment_analyser import SentimentAnalyser`), so run commands from the project root.
- The code is heavily commented for beginner readers. Keep that style: explain *why* each step exists in plain English when adding or changing code.
- Use type hints and Pydantic models for API request and response shapes.
- Return validation errors as `HTTPException(status_code=422, ...)`, matching the existing checks.

## Things to preserve

- **Offline model loading.** The model weights must load from `MODEL_DIR` with `local_files_only=True`. The only network access allowed is the tokenizer fallback in `_load_tokenizer()`.
- **Label order.** Index 0 is negative and index 1 is positive. Do not change this unless the model's `config.json` changes.
- **Load once.** Do not create a `SentimentAnalyser` per request; reuse `app.state.analyser`.
- **Inference lock.** Keep inference inside `self._inference_lock`.
- **Batch limit.** `POST /sentiment` accepts 1 to 100 non-empty texts.

## Don'ts

- Don't modify, retrain or replace files in `sarcasm_corrected_distilbert/` unless explicitly asked. `model.safetensors` is about 268 MB and is stored with Git LFS (`.gitattributes` tracks `*.safetensors` and `*.bin`).
- Don't remove the LFS rules from `.gitattributes` or add the weights to `.gitignore`. If the model fails to load with a missing or invalid weights error, check for an LFS pointer file first (`git lfs ls-files`, `git lfs pull`).
- Don't add new dependencies without updating `requirements.txt`.
