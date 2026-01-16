"""SFT (Supervised Fine-Tuning) utility functions."""

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase
import torch.nn as nn

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    """Tokenize the prompt and output strings, and construct a mask that is 1
    for the response tokens and 0 for other tokens (prompt or padding).

    Args:
        prompt_strs: list[str], the prompt strings.
        output_strs: list[str], the output strings.
        tokenizer: PreTrainedTokenizer, the tokenizer to use.

    Returns:
        dict[str, torch.Tensor]:
            "input_ids": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                the tokenized prompt and output strings, with the final token sliced off.
            "labels": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                shifted input_ids (i.e., the input_ids without the first token).
            "response_mask": torch.Tensor of shape (batch_size, max(prompt_and_output_lens) - 1):
                a mask on the response tokens in `labels`.
    """
    batch_size = len(prompt_strs)

    # Step 1: Tokenize prompts and outputs separately (without special tokens)
    # We need to know where prompt ends and response begins
    prompt_tokens_list = tokenizer(
        prompt_strs,
        add_special_tokens=False,
        return_attention_mask=False,
    )["input_ids"]

    output_tokens_list = tokenizer(
        output_strs,
        add_special_tokens=False,
        return_attention_mask=False,
    )["input_ids"]

    # Step 2: Concatenate prompt + output for each example
    full_sequences = []
    prompt_lengths = []
    for i in range(batch_size):
        full_seq = prompt_tokens_list[i] + output_tokens_list[i]
        full_sequences.append(full_seq)
        prompt_lengths.append(len(prompt_tokens_list[i]))

    # Step 3: Find max sequence length and pad
    max_seq_len = max(len(seq) for seq in full_sequences)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    # TODO(human): Implement the core logic to create padded_sequences, input_ids, labels, and response_mask
    #
    # Your task:
    # 1. Pad each sequence in full_sequences to max_seq_len using pad_token_id
    # 2. Create input_ids by removing the last token from each padded sequence
    # 3. Create labels by removing the first token from each padded sequence (this is the shifted version)
    # 4. Create response_mask where True indicates positions in labels that are response tokens
    #    - Response tokens start at position (prompt_length - 1) in labels (due to the shift)
    #    - Padding tokens should have mask = False
    #
    # Hint: The response_mask aligns with labels, not input_ids
    # Example for a single sequence:
    #   full_sequence:  [P1, P2, P3, R1, R2, PAD]  (P=prompt, R=response)
    #   input_ids:      [P1, P2, P3, R1, R2]       (remove last)
    #   labels:         [P2, P3, R1, R2, PAD]      (remove first)
    #   response_mask:  [F,  F,  T,  T,  F]        (R tokens in labels, excluding padding)
    #
    # Return a dict with keys "input_ids", "labels", "response_mask" as torch.Tensors
    all_input_ids = []
    all_labels = []
    all_response_masks = []
    for i in range(batch_size):
        padded_size = max_seq_len - len(full_sequences[i])
        # padded_prompt = [9707, 11, 1879, 0, 9707, 11, 1879, 0, PAD, PAD]
        padded_prompt = full_sequences[i] + [pad_token_id] * padded_size
        #step 2
        input_ids = padded_prompt[:-1] # why it call input_ids?
        #step 3
        # labels = [11, 1879, 0, 9707, 11, 1879, 0, PAD, PAD]
        labels = padded_prompt[1:]
        # step 4
        response_mask = [False if (j < prompt_lengths[i] - 1 or labels[j] == pad_token_id) else True for j in range(len(labels))]
        all_input_ids.append(input_ids)
        all_labels.append(labels)
        all_response_masks.append(response_mask)

    return {
        "input_ids": torch.tensor(all_input_ids),
        "labels": torch.tensor(all_labels),
        "response_mask": torch.tensor(all_response_masks)
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Compute the entropy of the logits over the final dimension.

    Entropy measures uncertainty in the model's predictions.
    H(p) = -sum(p * log(p)) where p = softmax(logits)

    Args:
        logits: torch.Tensor of shape (batch_size, seq_length, vocab_size)
            Raw model outputs (before softmax).

    Returns:
        torch.Tensor of shape (batch_size, seq_length):
            Entropy at each position in the sequence.
    """
    # TODO(human): Implement entropy computation
    #
    # Steps:
    # 1. Convert logits to probabilities using softmax over the last dimension (vocab)
    # 2. Compute log probabilities (use log_softmax for numerical stability)
    # 3. Apply entropy formula: H = -sum(p * log(p)) over the vocab dimension
    #
    # Hint: PyTorch has torch.softmax() and torch.log_softmax()
    # Hint: Use dim=-1 to operate on the last (vocab) dimension
    # Hint: After summing, the shape should go from (batch, seq, vocab) to (batch, seq)
    #
    # Example:
    #   logits shape: (2, 10, 100)
    #   output shape: (2, 10)
    softmax = nn.Softmax(dim=-1)
    log_softmax = nn.LogSoftmax(dim=-1)
    probs = softmax(logits)
    log_probs = log_softmax(logits)
    entropy = -torch.sum(probs * log_probs, dim=-1)
    return entropy


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    """Get the log-probs of the actual tokens that appeared (labels).

    Args:
        model: The language model.
        input_ids: torch.Tensor of shape (batch_size, sequence_length):
            the tokenized prompt and output.
        labels: torch.Tensor of shape (batch_size, sequence_length):
            shifted input_ids (the tokens we're predicting).
        return_token_entropy: bool, whether to return entropy at each position.

    Returns:
        dict[str, torch.Tensor]:
            "log_probs": shape (batch_size, sequence_length) - log-prob of each label token
            "token_entropy": shape (batch_size, sequence_length) - entropy (if requested)
    """
    # TODO(human): Implement log-prob extraction
    #
    # Steps:
    # 1. Run the model: logits = model(input_ids).logits
    #    - logits shape: (batch, seq, vocab_size)
    #
    # 2. Compute log_softmax over vocab dimension to get all log-probs
    #    - all_log_probs shape: (batch, seq, vocab_size)
    #
    # 3. Extract log-prob for each label token using gather()
    #    - labels shape: (batch, seq) → need to unsqueeze to (batch, seq, 1) for gather
    #    - Use: torch.gather(all_log_probs, dim=-1, index=labels.unsqueeze(-1))
    #    - Then squeeze back to (batch, seq)
    #
    # 4. If return_token_entropy, also compute entropy using compute_entropy()
    #
    # Return dict with "log_probs" and optionally "token_entropy"
    logits = model(input_ids).logits # Q: input_ids is the prompt+output? why we use this as input?shouldnt predict the output?
    log_softmax = nn.LogSoftmax(dim=-1)
    all_log_probs = log_softmax(logits)

    # Step A: unsqueeze adds a dimension at the end
    # labels.unsqueeze(-1)
    # Before: shape (2, 3)    → [[2, 0, 4], [1, 2, 3]]
    # After:  shape (2, 3, 1) → [[[2], [0], [4]],
    #                            [[1], [2], [3]]]
    # Step B: gather uses those indices to pick from all_log_probs
    # torch.gather(all_log_probs, dim=-1, index=labels.unsqueeze(-1))
    # For position [0, 0]: index is [2] → pick all_log_probs[0, 0, 2]

    log_probs = torch.gather(all_log_probs, dim = -1, index = labels.unsqueeze(-1)).squeeze(-1)
    response_entropy = compute_entropy(logits)
    return {
        "log_probs": log_probs,
        "token_entropy": response_entropy
    } if return_token_entropy else {
            "log_probs": log_probs,
        }


def masked_normalize(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
    normalize_constant: float = 1.0,
) -> torch.Tensor:
    """Sum over a dimension (considering only masked elements) and normalize.

    Args:
        tensor: torch.Tensor, the tensor to sum and normalize.
        mask: torch.Tensor, the mask. Only elements where mask=1 contribute.
        dim: int | None, dimension to sum along. If None, sum all elements.
        normalize_constant: float, divide the sum by this constant.

    Returns:
        torch.Tensor, the normalized sum of masked elements.
    """
    # TODO(human): Implement masked sum and normalize
    #
    # Steps:
    # 1. Zero out masked elements: masked_tensor = tensor * mask
    # 2. Sum along the specified dimension: torch.sum(masked_tensor, dim=dim)
    # 3. Divide by normalize_constant
    #
    # Example:
    #   tensor = [1.0, 2.0, 3.0, 4.0]
    #   mask   = [1,   0,   1,   0  ]  (keep positions 0 and 2)
    #   dim    = None (sum all)
    #   normalize_constant = 2.0
    #
    #   masked_tensor = [1.0, 0.0, 3.0, 0.0]
    #   sum = 4.0
    #   result = 4.0 / 2.0 = 2.0
    masked_tensor = tensor * mask
    summed = torch.sum(masked_tensor, dim=dim)
    return summed / normalize_constant


def sft_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    normalize_constant: float = 1.0
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute SFT loss and backprop gradients for a microbatch.

    SFT loss = -mean(log_probs) over response tokens only.
    We divide by gradient_accumulation_steps before backward() so gradients
    accumulate correctly across microbatches.

    Args:
        policy_log_probs: shape (batch_size, seq_length) - log-probs of tokens
        response_mask: shape (batch_size, seq_length) - True/1 for response tokens
        gradient_accumulation_steps: int - divide loss by this before backward
        normalize_constant: float - additional normalization factor

    Returns:
        tuple[loss, metadata_dict]:
            loss: scalar tensor (detached, for logging)
            metadata_dict: empty dict (placeholder for consistency with GRPO)
    """
    # TODO(human): Implement SFT microbatch training step
    #
    # Steps:
    # 1. Compute SFT loss using masked_normalize:
    #    - SFT loss = -sum(log_probs * mask) / normalize_constant
    #    - Use: loss = -masked_normalize(policy_log_probs, response_mask,
    #                                    dim=None, normalize_constant=normalize_constant)
    #
    # 2. Scale loss for gradient accumulation:
    #    - scaled_loss = loss / gradient_accumulation_steps
    #
    # 3. Backprop to accumulate gradients:
    #    - scaled_loss.backward()
    #
    # 4. Return (loss.detach(), {})
    #    - detach() so we don't keep computation graph for logging
    #    - empty dict for metadata (used in GRPO, not SFT)
    batch_size = policy_log_probs.shape[0]
    sft_loss = -masked_normalize(policy_log_probs, mask=response_mask, dim=None, normalize_constant=normalize_constant * batch_size)
    scaled_loss = sft_loss / gradient_accumulation_steps # Q: I still not following the scaled_loss

    scaled_loss.backward()
    return scaled_loss.detach(), {}

    raise NotImplementedError("Implement sft_microbatch_train_step")
