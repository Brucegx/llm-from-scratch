"""Quality filtering using Gopher heuristics from DeepMind."""

import re
import fasttext
from pathlib import Path


# Path to the trained quality classifier model
DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "quality_classifier.bin"


def gopher_quality_filter(text: str) -> bool:
    """
    Apply Gopher quality heuristics to filter low-quality documents.

    Based on DeepMind's Gopher paper filtering rules:
    1. Document must have 50-100,000 words (non-symbol words)
    2. Mean word length must be 3-10 characters
    3. Less than 30% of lines can end with ellipsis ("...")
    4. More than 80% of words must contain at least one alphabetic character

    Args:
        text: Text to evaluate

    Returns:
        True if text passes all quality filters, False otherwise

    Examples:
        >>> gopher_quality_filter("This is a quality document with enough words.")
        True
        >>> gopher_quality_filter("a b c d e")  # Too short
        False
    """
    if not text or not text.strip():
        return False

    lines = text.split('\n')

    # Split into words - use whitespace splitting
    words = text.split()

    # Filter to non-symbol words (words containing at least one alphanumeric)
    non_symbol_words = [w for w in words if any(c.isalnum() for c in w)]

    # Rule 1: Document must have 50-100,000 non-symbol words
    word_count = len(non_symbol_words)
    if word_count < 50 or word_count > 100000:
        return False

    # Rule 2: Mean word length must be 3-10 characters
    if non_symbol_words:
        mean_word_length = sum(len(w) for w in non_symbol_words) / len(non_symbol_words)
        if mean_word_length < 3 or mean_word_length > 10:
            return False

    # Rule 3: Less than 30% of lines can end with ellipsis
    if lines:
        lines_ending_with_ellipsis = sum(1 for line in lines if line.rstrip().endswith('...'))
        ellipsis_percentage = (lines_ending_with_ellipsis / len(lines)) * 100
        if ellipsis_percentage >= 30:
            return False

    # Rule 4: More than 80% of words must contain at least one alphabetic character
    if words:
        words_with_alphabetic = sum(1 for w in words if any(c.isalpha() for c in w))
        alphabetic_percentage = (words_with_alphabetic / len(words)) * 100
        if alphabetic_percentage <= 80:
            return False

    return True


# Module-level cache for quality classifier model
_quality_model_cache: fasttext.FastText._FastText | None = None
_quality_model_path_cache: Path | None = None


def classify_quality(
    text: str,
    model_path: Path = DEFAULT_MODEL_PATH
) -> tuple[str, float]:
    """
    Classify text quality using trained fastText classifier.

    Uses cached model instance to avoid reloading model on every call.

    Args:
        text: Text to classify
        model_path: Path to trained fastText model

    Returns:
        Tuple of (label, confidence) where:
        - label: "high_quality" or "low_quality"
        - confidence: Probability score between 0 and 1

    Examples:
        >>> classify_quality("Machine learning is a subset of AI...")
        ('high_quality', 0.95)
        >>> classify_quality("CLICK HERE NOW!!! FREE MONEY!!!")
        ('low_quality', 0.92)
    """
    global _quality_model_cache, _quality_model_path_cache

    if not text or not text.strip():
        return ("low_quality", 1.0)

    # Check if model exists
    if not model_path.exists():
        raise FileNotFoundError(
            f"Quality classifier model not found at {model_path}. "
            f"Train the model first using scripts/train_quality_classifier_local.py"
        )

    # Load model once and cache it
    if _quality_model_cache is None or _quality_model_path_cache != model_path:
        _quality_model_cache = fasttext.load_model(str(model_path))
        _quality_model_path_cache = model_path

    # Normalize text for fastText (single line, normalized whitespace)
    normalized_text = ' '.join(text.split())

    # Predict
    # fastText returns: (__label__class,), (probability,)
    prediction = _quality_model_cache.predict(normalized_text)
    label_with_prefix = prediction[0][0]
    confidence = float(prediction[1][0])

    # Remove __label__ prefix
    label = label_with_prefix.replace('__label__', '')

    # Map to expected format: high_quality -> wiki, low_quality -> cc
    if label == 'high_quality':
        label = 'wiki'
    elif label == 'low_quality':
        label = 'cc'

    return (label, confidence)
