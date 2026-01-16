"""Data utilities for SFT training."""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase


# Template from prompts/alpaca_sft.prompt
ALPACA_TEMPLATE = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{response}"""


class PackedSFTDataset(Dataset):
    """Dataset of packed sequences for efficient SFT training."""

    def __init__(self, examples: list[dict]):
        """
        Args:
            examples: List of dicts with "input_ids" and "labels" keys,
                     each of shape (seq_length,)
        """
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.examples[idx]["input_ids"], dtype=torch.long),
            "labels": torch.tensor(self.examples[idx]["labels"], dtype=torch.long),
        }


def get_packed_sft_dataset(
    tokenizer: PreTrainedTokenizerBase,
    dataset_path: str | Path,
    seq_length: int,
    shuffle: bool,
) -> Dataset:
    """Create a packed dataset for SFT training.

    Packing means:
    1. Format each example with the Alpaca template
    2. Tokenize and concatenate ALL examples into one long sequence
    3. Split into chunks of seq_length
    4. Each chunk has input_ids and labels (shifted by 1)

    Args:
        tokenizer: Tokenizer to use
        dataset_path: Path to JSONL file with "prompt" and "response" fields
        seq_length: Length of each packed sequence
        shuffle: Whether to shuffle examples before packing

    Returns:
        Dataset with "input_ids" and "labels" of shape (seq_length,)
    """
    # TODO(human): Implement packed SFT dataset
    #
    # Step 1: Load JSONL data
    # examples = []
    # with open(dataset_path) as f:
    #     for line in f:
    #         examples.append(json.loads(line))
    #
    # Step 2: Shuffle if requested
    # if shuffle:
    #     random.shuffle(examples)
    #
    # Step 3: Format each example with template and concatenate
    # all_text = ""
    # for ex in examples:
    #     formatted = ALPACA_TEMPLATE.format(
    #         instruction=ex["prompt"],
    #         response=ex["response"]
    #     )
    #     all_text += formatted
    #
    # Step 4: Prepend BOS token and tokenize
    # all_text = tokenizer.bos_token + all_text
    # all_tokens = tokenizer.encode(all_text, add_special_tokens=False)
    # Step 5: Split into chunks of (seq_length + 1) so we can create
    #         input_ids (first seq_length) and labels (last seq_length)
    # packed_examples = []
    # for i in range(0, len(all_tokens) - seq_length, seq_length):
    #     chunk = all_tokens[i : i + seq_length + 1]
    #     if len(chunk) == seq_length + 1:
    #         packed_examples.append({
    #             "input_ids": chunk[:-1],  # First seq_length tokens
    #             "labels": chunk[1:],       # Last seq_length tokens (shifted)
    #         })
    # The Shifting Logic
    #   chunk = [A, B, C, D, E]  # 5 tokens (seq_length + 1 = 4 + 1)

    #   input_ids = chunk[:-1]   # [A, B, C, D]  ← Model sees these
    #   labels    = chunk[1:]    # [B, C, D, E]  ← Model should predict these

    #   Visual Explanation

    #   Position:      0    1    2    3    4
    #   Chunk:        [A]  [B]  [C]  [D]  [E]
    #                  │    │    │    │    │
    #                  ▼    ▼    ▼    ▼    │
    #   input_ids:    [A]  [B]  [C]  [D]   │   (chunk[:-1], drop last)
    #                       │    │    │    │
    #                       ▼    ▼    ▼    ▼
    #   labels:            [B]  [C]  [D]  [E]  (chunk[1:], drop first)
    # Step 6: Return as Dataset
    # return PackedSFTDataset(packed_examples)
    examples = []
    with open(dataset_path) as f:
        for line in f:
            examples.append(json.loads(line))

    if shuffle:
        random.shuffle(examples)

    all_text = ""

    for ex in examples:
        formatted_text = ALPACA_TEMPLATE.format(
            instruction=ex["prompt"],
            response=ex["response"]
        )
        # Each example: BOS + formatted_text + EOS
        all_text += tokenizer.bos_token + formatted_text + tokenizer.eos_token

    all_token = tokenizer.encode(all_text, add_special_tokens=False)

    packed_examples = []
    for i in range(0, len(all_token) - seq_length, seq_length):
        chunk = all_token[i : i + seq_length + 1]
        if len(chunk) == seq_length + 1:
            packed_examples.append(
                {
                    "input_ids" : chunk[:-1],
                    "labels": chunk[1:]
                }
            )
    return PackedSFTDataset(packed_examples)


def iterate_batches(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
):
    """Create a DataLoader that iterates over the dataset in batches.

    Args:
        dataset: PyTorch Dataset
        batch_size: Number of examples per batch
        shuffle: Whether to shuffle

    Returns:
        DataLoader
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
