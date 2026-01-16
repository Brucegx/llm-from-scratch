"""Language identification using fastText."""

import fasttext
from pathlib import Path


# Path to the fastText language ID model
DEFAULT_MODEL_PATH = Path(__file__).parent.parent / "models" / "lid.176.bin"


class LanguageIdentifier:
    """Language identification using fastText lid.176 model."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH):
        """
        Initialize language identifier.

        Args:
            model_path: Path to fastText language ID model
        """
        # Suppress fastText warnings
        fasttext.FastText.eprint = lambda x: None
        self.model = fasttext.load_model(str(model_path))

    def identify(self, text: str) -> tuple[str, float]:
        """
        Identify the language of the given text.

        Args:
            text: Text to identify language for

        Returns:
            Tuple of (language_code, confidence_score)
            - language_code: ISO 639-1 code (e.g., "en", "zh")
            - confidence_score: Float between 0 and 1

        Examples:
            >>> identifier = LanguageIdentifier()
            >>> identifier.identify("Hello world")
            ('en', 0.99)
            >>> identifier.identify("你好世界")
            ('zh', 0.98)
        """
        # fastText expects single-line text
        text_clean = text.replace('\n', ' ').strip()

        if not text_clean:
            return ("unknown", 0.0)

        # Predict returns: (('__label__en',), array([0.99]))
        prediction = self.model.predict(text_clean)

        # Extract language code (remove '__label__' prefix)
        label = prediction[0][0]
        language_code = label.replace('__label__', '')

        # Extract confidence score
        confidence = float(prediction[1][0])

        return (language_code, confidence)


# Module-level cache for language identifier
_language_identifier_cache: LanguageIdentifier | None = None
_language_model_path_cache: Path | None = None


def identify_language(text: str, model_path: str | Path = DEFAULT_MODEL_PATH) -> tuple[str, float]:
    """
    Convenience function for language identification.

    Uses cached identifier instance to avoid reloading model on every call.

    Args:
        text: Text to identify language for
        model_path: Path to fastText language ID model

    Returns:
        Tuple of (language_code, confidence_score)
    """
    global _language_identifier_cache, _language_model_path_cache

    # Convert to Path for comparison
    model_path = Path(model_path) if isinstance(model_path, str) else model_path

    # Load model once and cache it
    if _language_identifier_cache is None or _language_model_path_cache != model_path:
        _language_identifier_cache = LanguageIdentifier(model_path)
        _language_model_path_cache = model_path

    return _language_identifier_cache.identify(text)
