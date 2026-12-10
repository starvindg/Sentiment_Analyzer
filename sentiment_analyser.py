# Path provides a safe way to work with file and directory paths.
from pathlib import Path
# Lock prevents two API requests from running inference simultaneously.
from threading import Lock
# These types document the kinds of values accepted and returned by functions.
from typing import Dict, List, Union

# PyTorch performs the mathematical operations used by the model.
import torch
# Transformers supplies the Hugging Face tokenizer and model classes.
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# MODEL_ID is the model's name on the Hugging Face Hub. It is only needed as a
# fallback when tokenizer files are not already available locally.
MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

# __file__ is the path to this Python file. Its parent is the project folder,
# so MODEL_DIR works even when the program is started from another directory.
MODEL_DIR = Path(__file__).resolve().parent / "sarcasm_corrected_distilbert"


class SentimentAnalyser:
    """Load the model once and use it for repeated sentiment predictions."""

    def __init__(self) -> None:
        """Load the stored tokenizer and model when an object is created."""

        # A saved Hugging Face model needs a configuration file and a weights
        # file. Depending on how it was saved, the weights can use either name.
        config_file = MODEL_DIR / "config.json"
        has_weights = any(
            (MODEL_DIR / filename).is_file()
            for filename in ("model.safetensors", "pytorch_model.bin")
        )

        # Stop immediately with a useful error if the stored model is missing.
        if not config_file.is_file() or not has_weights:
            raise FileNotFoundError(
                f"No complete stored model was found at {MODEL_DIR}"
            )

        # The tokenizer changes text into numbers that DistilBERT understands.
        self.tokenizer = self._load_tokenizer()

        # local_files_only=True guarantees that loading the model weights does
        # not contact Hugging Face. The weights must come from MODEL_DIR.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_DIR,
            local_files_only=True,
        )

        # Evaluation mode disables training-only behavior such as dropout.
        self.model.eval()

        # The API can receive multiple requests at once. The lock lets only one
        # request use this model instance at a time.
        self._inference_lock = Lock()

    @staticmethod
    def _load_tokenizer():
        """Load a local tokenizer, using the Hugging Face cache as fallback."""

        # vocab.txt is the main vocabulary file used by this tokenizer. If it
        # exists beside the model, load everything from the project directory.
        if (MODEL_DIR / "vocab.txt").is_file():
            return AutoTokenizer.from_pretrained(
                MODEL_DIR,
                local_files_only=True,
            )

        # An older saved model might have weights but no tokenizer. First check
        # Hugging Face's computer-wide cache without using the internet.
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                MODEL_ID,
                local_files_only=True,
            )
        except OSError:
            # If it is not cached, this is the only branch that downloads it.
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        # Save the tokenizer beside the model so future runs are fully local.
        tokenizer.save_pretrained(MODEL_DIR)
        return tokenizer

    def analyse(self, texts: Union[str, List[str]]) -> List[Dict[str, object]]:
        """Return positive and negative sentiment scores for one or more texts."""

        # The method accepts either "one string" or ["a", "list", "of strings"].
        # Converting a single string to a list gives the rest of the method one
        # consistent input shape to work with.
        if isinstance(texts, str):
            texts = [texts]

        # Tokenization turns each sentence into tensors (multidimensional
        # arrays of numbers). Padding lets different-length sentences form one
        # batch, while truncation shortens input beyond the model's limit.
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

        # inference_mode avoids storing training information, saving memory.
        # The model returns raw values called logits. softmax converts them into
        # probabilities whose total is approximately 1.0 for each sentence.
        with self._inference_lock, torch.inference_mode():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)

        # Each result is represented as a dictionary ready to become JSON.
        results: List[Dict[str, object]] = []

        # zip pairs each original text with its two calculated probabilities.
        for text, scores in zip(texts, probabilities):
            # This particular model uses index 0 for negative and 1 for positive.
            # item() changes a one-value PyTorch tensor into a Python float.
            negative_score = scores[0].item()
            positive_score = scores[1].item()

            results.append(
                {
                    "text": text,
                    "sentiment": (
                        "Positive"
                        if positive_score > negative_score
                        else "Negative"
                    ),
                    "negative_score": negative_score,
                    "positive_score": positive_score,
                }
            )

        # Return the completed list to the API endpoint.
        return results
