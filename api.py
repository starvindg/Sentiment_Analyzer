# asynccontextmanager helps us run setup code when the API starts.
from contextlib import asynccontextmanager
from typing import List

# FastAPI provides the web application and endpoint tools.
from fastapi import FastAPI, HTTPException, Request
# Pydantic checks that incoming and outgoing JSON has the expected structure.
from pydantic import BaseModel

from sentiment_analyser import SentimentAnalyser


# This class describes the JSON that callers must send to POST /sentiment.
# For example: {"texts": ["I loved it", "I hated it"]}
class SentimentRequest(BaseModel):
    texts: List[str]


# This class describes one sentiment result returned by the API.
class SentimentResult(BaseModel):
    text: str
    sentiment: str
    negative_score: float
    positive_score: float


# The complete response wraps all individual results in a "results" list.
class SentimentResponse(BaseModel):
    results: List[SentimentResult]


# FastAPI runs this function once when the application starts.
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Store the analyser on app.state so every request can reuse the same
    # model. Loading a machine-learning model for every request would be slow.
    app.state.analyser = SentimentAnalyser()

    # Everything before yield is startup code. FastAPI serves requests while
    # paused at yield. Code after yield would run during server shutdown.
    yield


# Create the FastAPI application. The title and version appear in /docs.
app = FastAPI(
    title="Sentiment Analyser API",
    version="1.0.0",
    lifespan=lifespan,
)


# The decorator connects the health() function to GET /health.
# This small endpoint lets users or monitoring tools check that the API is up.
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# The decorator connects this function to POST /sentiment.
# response_model tells FastAPI how to validate and document the returned JSON.
@app.post("/sentiment", response_model=SentimentResponse)
def analyse_sentiment(payload: SentimentRequest, request: Request) -> dict:
    # Reject a request with no texts. HTTP 422 means that the request data was
    # understood, but it did not pass validation.
    if not payload.texts:
        raise HTTPException(status_code=422, detail="Provide at least one text")

    # A limit protects the server from accidentally receiving a huge batch.
    if len(payload.texts) > 100:
        raise HTTPException(
            status_code=422,
            detail="A maximum of 100 texts is allowed per request",
        )

    # strip() removes spaces temporarily. A string containing only spaces is
    # therefore treated as empty and rejected.
    if any(not text.strip() for text in payload.texts):
        raise HTTPException(status_code=422, detail="Texts cannot be empty")

    # Retrieve the analyser created during startup and analyse the whole batch.
    results = request.app.state.analyser.analyse(payload.texts)

    # FastAPI converts this Python dictionary into a JSON response.
    return {"results": results}
