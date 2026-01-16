"""HTML to text extraction using Resiliparse."""

from resiliparse.parse.encoding import detect_encoding
from resiliparse.extract.html2text import extract_plain_text


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    """
    Extract plain text from HTML bytes.

    Args:
        html_bytes: Raw HTML content as bytes

    Returns:
        Extracted plain text, or None if extraction fails

    Uses:
        - Resiliparse for encoding detection and text extraction
        - Handles non-UTF8 encodings automatically
    """
    if not html_bytes:
        return None

    try:
        # Detect encoding (handles non-UTF8)
        encoding = detect_encoding(html_bytes)

        # Decode bytes to string
        try:
            html_string = html_bytes.decode(encoding or 'utf-8')
        except (UnicodeDecodeError, LookupError):
            # Fallback to UTF-8 with error handling
            html_string = html_bytes.decode('utf-8', errors='replace')

        # Extract plain text
        text = extract_plain_text(html_string)

        return text if text else None

    except Exception:
        # If anything fails, return None
        return None
