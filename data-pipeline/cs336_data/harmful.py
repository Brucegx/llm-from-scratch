"""Harmful content classification using fastText (NSFW and toxic speech)."""

import fasttext
from pathlib import Path


# Paths to Dolma's fastText models
MODELS_DIR = Path(__file__).parent.parent / "models"
DEFAULT_NSFW_MODEL_PATH = MODELS_DIR / "dolma-jigsaw-fasttext-bigrams-nsfw.bin"
DEFAULT_TOXIC_MODEL_PATH = MODELS_DIR / "dolma-jigsaw-fasttext-bigrams-hatespeech.bin"


class NSFWClassifier:
    """NSFW content classifier using Dolma's fastText model."""

    def __init__(self, model_path: str | Path = DEFAULT_NSFW_MODEL_PATH):
        """
        Initialize NSFW classifier.

        Args:
            model_path: Path to fastText NSFW model
        """
        # Suppress fastText warnings
        fasttext.FastText.eprint = lambda x: None
        self.model = fasttext.load_model(str(model_path))

    def classify(self, text: str) -> tuple[str, float]:
        """
        Classify text as NSFW or non-NSFW.

        Args:
            text: Text to classify

        Returns:
            Tuple of (label, confidence)
            - label: "nsfw" or "non-nsfw"
            - confidence: Float between 0 and 1

        Examples:
            >>> classifier = NSFWClassifier()
            >>> classifier.classify("Inappropriate content here")
            ('nsfw', 0.95)
            >>> classifier.classify("Normal discussion about topics")
            ('non-nsfw', 0.99)
        """
        # fastText expects single-line text
        text_clean = text.replace('\n', ' ').strip()

        if not text_clean:
            return ("non-nsfw", 1.0)

        # Predict returns: (('__label__nsfw',), array([0.95]))
        prediction = self.model.predict(text_clean)

        # Extract label (remove '__label__' prefix)
        label = prediction[0][0]
        label_clean = label.replace('__label__', '')

        # Extract confidence score
        confidence = float(prediction[1][0])

        return (label_clean, confidence)


class ToxicSpeechClassifier:
    """Toxic speech classifier using Dolma's fastText model."""

    def __init__(self, model_path: str | Path = DEFAULT_TOXIC_MODEL_PATH):
        """
        Initialize toxic speech classifier.

        Args:
            model_path: Path to fastText toxic speech model
        """
        # Suppress fastText warnings
        fasttext.FastText.eprint = lambda x: None
        self.model = fasttext.load_model(str(model_path))

    def classify(self, text: str) -> tuple[str, float]:
        """
        Classify text as toxic or non-toxic.

        Args:
            text: Text to classify

        Returns:
            Tuple of (label, confidence)
            - label: "toxic" or "non-toxic"
            - confidence: Float between 0 and 1

        Examples:
            >>> classifier = ToxicSpeechClassifier()
            >>> classifier.classify("You're an idiot")
            ('toxic', 0.92)
            >>> classifier.classify("I respectfully disagree")
            ('non-toxic', 0.98)
        """
        # fastText expects single-line text
        text_clean = text.replace('\n', ' ').strip()

        if not text_clean:
            return ("non-toxic", 1.0)

        # Predict returns: (('__label__toxic',), array([0.92]))
        prediction = self.model.predict(text_clean)

        # Extract label (remove '__label__' prefix)
        label = prediction[0][0]
        label_clean = label.replace('__label__', '')

        # Extract confidence score
        confidence = float(prediction[1][0])

        return (label_clean, confidence)


# Module-level caches for singleton classifiers
_nsfw_classifier_cache: NSFWClassifier | None = None
_toxic_classifier_cache: ToxicSpeechClassifier | None = None


def classify_nsfw(text: str, model_path: str | Path = DEFAULT_NSFW_MODEL_PATH) -> tuple[str, float]:
    """
    Convenience function for NSFW classification.

    Uses cached classifier instance to avoid reloading model on every call.

    Args:
        text: Text to classify
        model_path: Path to fastText NSFW model

    Returns:
        Tuple of (label, confidence)
    """
    global _nsfw_classifier_cache

    # Load model once and cache it
    if _nsfw_classifier_cache is None:
        _nsfw_classifier_cache = NSFWClassifier(model_path)

    return _nsfw_classifier_cache.classify(text)


def classify_toxic_speech(text: str, model_path: str | Path = DEFAULT_TOXIC_MODEL_PATH) -> tuple[str, float]:
    """
    Convenience function for toxic speech classification.

    Uses cached classifier instance to avoid reloading model on every call.

    Args:
        text: Text to classify
        model_path: Path to fastText toxic speech model

    Returns:
        Tuple of (label, confidence)
    """
    global _toxic_classifier_cache

    # Load model once and cache it
    if _toxic_classifier_cache is None:
        _toxic_classifier_cache = ToxicSpeechClassifier(model_path)

    return _toxic_classifier_cache.classify(text)
