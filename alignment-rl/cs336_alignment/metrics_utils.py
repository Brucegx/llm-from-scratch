"""Metrics utilities for parsing model outputs."""

import re
from typing import Any


def parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """Parse model output to extract A/B/C/D answer for MMLU.

    Looks for patterns like "answer is B", "answer: A", or standalone letters.

    Args:
        mmlu_example: dict with "subject", "question", "options", "answer" keys
        model_output: str with the model's response

    Returns:
        One of "A", "B", "C", "D" if found, else None
    """
    # TODO(human): Implement MMLU response parsing
    #
    # Strategy:
    # 1. Search for patterns like "answer is X", "answer: X", "answer X"
    # 2. X should be A, B, C, or D (case insensitive)
    # 3. Return the matched letter (uppercase), or None if not found
    #
    # Example patterns to match:
    #   "The correct answer is B" → "B"
    #   "Answer: A" → "A"
    #   "The answer is (C)" → "C"
    pattern = r'answer\s*(?:is|:)?\s*([A-Da-d])'
    match = re.search(pattern, model_output)
    if match:
        letter = match.group(1)
        return letter
    else:
        return None

    raise NotImplementedError("Implement parse_mmlu_response")


def parse_gsm8k_response(model_output: str) -> str | None:
    """Parse model output to extract numeric answer for GSM8K.

    Extracts the LAST number that appears in the output.

    Args:
        model_output: str with the model's response

    Returns:
        str with the last number found, or None if no numbers
    """
    # TODO(human): Implement GSM8K response parsing
    #
    # Strategy:
    # 1. Use regex to find all numbers in the output
    # 2. Numbers can be integers or decimals (e.g., "72", "3.14")
    # 3. Return the LAST number found as a string
    # 4. Return None if no numbers found
    #
    # Example:
    #   "48/2 = 24 clips... 48+24 = 72 clips" → "72"
    numbers = re.findall(r'\d+', model_output)
    if numbers:
        return numbers[-1]
    else:
        return None
    raise NotImplementedError("Implement parse_gsm8k_response")
