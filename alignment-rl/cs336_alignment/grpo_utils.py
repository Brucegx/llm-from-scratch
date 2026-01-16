"""GRPO (Group Relative Policy Optimization) utility functions."""

import torch
from typing import Callable


def compute_group_normalized_rewards(
    reward_fn: Callable,
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    advantage_eps: float,
    normalize_by_std: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute rewards for each rollout response, normalized within groups.

    For GRPO, we generate `group_size` responses per prompt. Then we normalize
    rewards within each group to get advantages. This eliminates the need for
    a separate value network.

    Args:
        reward_fn: Callable[[str, str], dict] that takes (response, ground_truth)
            and returns a dict with at least "reward" key.
        rollout_responses: list[str] of length (n_prompts * group_size).
            The rollout responses, ordered so that responses to the same
            prompt are contiguous (e.g., [p1_r1, p1_r2, p1_r3, p2_r1, p2_r2, ...]).
        repeated_ground_truths: list[str] of length (n_prompts * group_size).
            Ground truths repeated group_size times for each prompt.
        group_size: int, number of responses per prompt.
        advantage_eps: float, small epsilon added to std to avoid division by zero.
        normalize_by_std: bool, if True divide by (std + eps), else just subtract mean.

    Returns:
        tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
            - normalized_rewards: shape (n_prompts * group_size,)
            - raw_rewards: shape (n_prompts * group_size,)
            - metadata: dict with any statistics you want to log
    """
    # TODO(human): Implement group-normalized rewards
    #
    # Algorithm:
    # 1. Compute raw rewards for each (response, ground_truth) pair
    #    raw_rewards = [reward_fn(resp, gt)["reward"] for resp, gt in zip(...)]
    #
    # 2. Reshape to groups: (n_prompts, group_size)
    #    grouped = raw_rewards.view(n_prompts, group_size)
    #
    # 3. Compute mean and std for each group (along dim=1, keepdim=True)
    #    group_mean = grouped.mean(dim=1, keepdim=True)
    #    group_std = grouped.std(dim=1, keepdim=True)
    #
    # 4. Normalize within each group:
    #    if normalize_by_std:
    #        normalized = (grouped - group_mean) / (group_std + advantage_eps)
    #    else:
    #        normalized = grouped - group_mean
    #
    # 5. Flatten back to 1D
    #    normalized_rewards = normalized.view(-1)
    #
    # 6. Return (normalized_rewards, raw_rewards, metadata_dict)
    #
    # Example with group_size=3:
    #   raw_rewards = [0.8, 0.3, 0.5,   0.9, 0.1, 0.6]  # 2 prompts, 3 responses each
    #   grouped     = [[0.8, 0.3, 0.5], [0.9, 0.1, 0.6]]
    #   group_means = [[0.53],          [0.53]]
    #   normalized (no std) = [[0.27, -0.23, -0.03], [0.37, -0.43, 0.07]]
    #   flattened  = [0.27, -0.23, -0.03, 0.37, -0.43, 0.07]

    # 1. Compute raw rewards for each (response, ground_truth) pair
    raw_rewards = [reward_fn(response, gt)["reward"] for response, gt in
                   zip(rollout_responses, repeated_ground_truths)]
    raw_rewards = torch.tensor(raw_rewards)
    # 2. Reshape to groups: (n_prompts, group_size)
    grouped_rewards = raw_rewards.view(-1, group_size)

    # 3. Compute mean and std for each group (along dim=1, keepdim=True)
    grouped_mean = grouped_rewards.mean(dim=1, keepdim=True)
    grouped_std = grouped_rewards.std(dim=1, keepdim=True)

    # 4. Normalize within each group:
    if normalize_by_std:
        normalized = (grouped_rewards - grouped_mean) / (grouped_std + advantage_eps)
    else:
        normalized = (grouped_rewards - grouped_mean)

    # 5. Flatten back to 1D
    normalized_rewards = normalized.view(-1)

    return normalized_rewards, raw_rewards, {}

    raise NotImplementedError("Implement compute_group_normalized_rewards")


def compute_naive_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute naive policy gradient loss (REINFORCE without baseline).

    The policy gradient theorem says:
        ∇J = E[∇log π(a|s) * R]

    For language models:
        loss = -log_prob(token) * reward  (negative because we minimize)

    Args:
        raw_rewards_or_advantages: shape (batch_size, 1) - rewards/advantages per sample
        policy_log_probs: shape (batch_size, seq_length) - log-prob of each token

    Returns:
        torch.Tensor of shape (batch_size, seq_length): per-token loss
    """
    # TODO(human): Implement naive policy gradient loss
    #
    # This is very simple:
    # loss = -policy_log_probs * raw_rewards_or_advantages
    #
    # Note: rewards have shape (batch, 1), log_probs have shape (batch, seq)
    # The broadcasting should work automatically.
    loss = - policy_log_probs * raw_rewards_or_advantages
    return loss
    raise NotImplementedError("Implement compute_naive_policy_gradient_loss")


def compute_grpo_clip_loss(
    advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute GRPO-Clip loss (similar to PPO clip objective).

    GRPO uses the same clipping mechanism as PPO to limit how much the policy
    can change in a single update:

        ratio = exp(policy_log_probs - old_log_probs)  # π_new / π_old
        clipped_ratio = clip(ratio, 1-ε, 1+ε)
        loss = -min(ratio * A, clipped_ratio * A)

    Args:
        advantages: shape (batch_size, 1) - group-normalized advantages
        policy_log_probs: shape (batch_size, seq_length) - current policy log-probs
        old_log_probs: shape (batch_size, seq_length) - old policy log-probs (frozen)
        cliprange: float, the clipping epsilon (e.g., 0.1 or 0.2)

    Returns:
        tuple[torch.Tensor, dict]:
            - loss: shape (batch_size, seq_length) - per-token loss
            - metadata: dict with "ratio" tensor for computing clip fraction
    """
    # TODO(human): Implement GRPO clip loss
    #
    # Steps:
    # 1. Compute probability ratio:
    #    ratio = torch.exp(policy_log_probs - old_log_probs)
    #
    # 2. Compute clipped ratio:
    #    clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
    #
    # 3. Compute both objective terms:
    #    obj1 = ratio * advantages
    #    obj2 = clipped_ratio * advantages
    #
    # 4. Take the minimum (pessimistic bound) and negate for loss:
    #    loss = -torch.min(obj1, obj2)
    #
    # 5. Return loss and metadata with "ratio" for logging
    ratio = torch.exp(policy_log_probs - old_log_probs)

    clipped_ratio = torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)

    loss = -torch.min(ratio * advantages, clipped_ratio * advantages)
    return loss, {"ratio": ratio}
    raise NotImplementedError("Implement compute_grpo_clip_loss")


def compute_policy_gradient_loss(
    policy_log_probs: torch.Tensor,
    loss_type: str,
    raw_rewards: torch.Tensor,
    advantages: torch.Tensor,
    old_log_probs: torch.Tensor,
    cliprange: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Wrapper that delegates to the appropriate loss function.

    Args:
        policy_log_probs: shape (batch_size, seq_length)
        loss_type: one of "no_baseline", "reinforce_with_baseline", "grpo_clip"
        raw_rewards: shape (batch_size, 1) - raw rewards (for no_baseline)
        advantages: shape (batch_size, 1) - normalized advantages
        old_log_probs: shape (batch_size, seq_length) - old policy log-probs
        cliprange: float - clipping epsilon

    Returns:
        tuple[torch.Tensor, dict]: (loss, metadata)
    """
    # TODO(human): Implement the wrapper
    #
    # if loss_type == "no_baseline":
    #     return compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs), {}
    # elif loss_type == "reinforce_with_baseline":
    #     return compute_naive_policy_gradient_loss(advantages, policy_log_probs), {}
    # elif loss_type == "grpo_clip":
    #     return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    if loss_type == "no_baseline":
        return compute_naive_policy_gradient_loss(raw_rewards, policy_log_probs), {}
    elif loss_type == "reinforce_with_baseline":
        return compute_naive_policy_gradient_loss(advantages, policy_log_probs), {}
    elif loss_type == "grpo_clip":
        return compute_grpo_clip_loss(advantages, policy_log_probs, old_log_probs, cliprange)
    raise NotImplementedError("Implement compute_policy_gradient_loss")


def masked_mean(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    dim: int | None = None,
) -> torch.Tensor:
    """Compute mean of tensor considering only masked elements.

    Args:
        tensor: torch.Tensor, the tensor to compute mean over.
        mask: torch.Tensor, binary mask (1 = include, 0 = exclude).
        dim: int | None, dimension to reduce. If None, reduce all dimensions.

    Returns:
        torch.Tensor, the masked mean.
    """
    # TODO(human): Implement masked mean
    #
    # This is similar to masked_normalize but divides by count instead of constant:
    # 1. Zero out masked elements: masked_tensor = tensor * mask
    # 2. Sum along dimension: total = torch.sum(masked_tensor, dim=dim)
    # 3. Count valid elements: count = torch.sum(mask, dim=dim)
    # 4. Return mean: total / count
    mask_float = mask.float()
    masked_tensor = tensor * mask_float
    total = torch.sum(masked_tensor, dim=dim)
    count = torch.sum(mask_float, dim=dim)
    return total / count
    raise NotImplementedError("Implement masked_mean")


def grpo_microbatch_train_step(
    policy_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    gradient_accumulation_steps: int,
    loss_type: str,
    raw_rewards: torch.Tensor | None = None,
    advantages: torch.Tensor | None = None,
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute GRPO loss and backprop gradients for a microbatch.

    Similar to sft_microbatch_train_step but uses policy gradient loss.

    Args:
        policy_log_probs: shape (batch_size, seq_length)
        response_mask: shape (batch_size, seq_length) - True/1 for response tokens
        gradient_accumulation_steps: int
        loss_type: one of "no_baseline", "reinforce_with_baseline", "grpo_clip"
        raw_rewards: shape (batch_size, 1) - raw rewards
        advantages: shape (batch_size, 1) - normalized advantages
        old_log_probs: shape (batch_size, seq_length) - old policy log-probs
        cliprange: float - clipping epsilon

    Returns:
        tuple[loss, metadata_dict]
    """
    # TODO(human): Implement GRPO microbatch training step
    #
    # Steps:
    # 1. Compute per-token loss using compute_policy_gradient_loss
    #    per_token_loss, metadata = compute_policy_gradient_loss(...)
    #
    # 2. Take masked mean over response tokens
    #    loss = masked_mean(per_token_loss, response_mask, dim=None)
    #
    # 3. Scale for gradient accumulation
    #    scaled_loss = loss / gradient_accumulation_steps
    #
    # 4. Backward pass
    #    scaled_loss.backward()
    #
    # 5. Return (loss.detach(), metadata)

    # Q: where we define the cliprange?
    # Q: where we use compute_group_normalized_rewards? I can't link compute_group_normalized_rewards to rest of work. we have the p_1_r_1, p_2_r_2 such things and get the rewards, so we calculate the rewards and where we convert to policy_log_probs? is the raw_rewards is the compute_group_normalized_rewards?
    # Q: where advantages from?
    # Q: My understanding the GRPO is for choose the better one, but so far what we implement relect this concept? if where? 
    per_token_loss, metadata = compute_policy_gradient_loss(policy_log_probs, loss_type, raw_rewards, advantages, old_log_probs, cliprange)

    loss = masked_mean(per_token_loss, response_mask)

    scaled_loss = loss / gradient_accumulation_steps

    scaled_loss.backward()

    return (loss.detach(), metadata)
    raise NotImplementedError("Implement grpo_microbatch_train_step")
