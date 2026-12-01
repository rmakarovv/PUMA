"""Full-sequence or blockwise confidence decoding with padding isolation."""
import math
import torch


def pack_prompts(prompts, generation_length, pad_id, mask_id, device):
    if not prompts or any(not p for p in prompts):
        raise ValueError("Every prompt must be nonempty")
    width = max(map(len, prompts))
    inputs = torch.full((len(prompts), width + generation_length), pad_id,
                        dtype=torch.long, device=device)
    attention = torch.zeros_like(inputs)
    for row, prompt in enumerate(prompts):
        if mask_id in prompt:
            raise ValueError("Prompt contains the diffusion mask token")
        inputs[row, width - len(prompt):width] = torch.tensor(prompt, device=device)
        attention[row, width - len(prompt):] = 1
    inputs[:, width:] = mask_id
    positions = (attention.cumsum(dim=1) - 1).clamp_min(0)
    return inputs, attention, positions


def choose_reveals(logits, remaining, mask_id, count):
    # Float32 normalization; argmax/confidence are at the SAME token position.
    scores = logits.float()
    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite model logits")
    # A mask cannot be a committed output token. EOS/pad remain valid predictions.
    scores[..., mask_id] = -torch.inf
    best_logit, predictions = scores.max(dim=-1)
    confidence = best_logit - scores.logsumexp(dim=-1)
    confidence = confidence.masked_fill(~remaining, -torch.inf)
    indices = confidence.topk(min(count, remaining.shape[1]), dim=1).indices
    selected = torch.zeros_like(remaining)
    selected.scatter_(1, indices, True)
    return predictions, selected & remaining


@torch.inference_mode()
def generate(model, prompts, *, generation_length, unmasking_num, pad_id, mask_id, device,
             block_size=None, total_length=None):
    if total_length is not None:
        if generation_length is not None or block_size is not None:
            raise ValueError("Fixed total length requires full decoding and no separate response budget")
        return generate_fixed_total(model, prompts, total_length=total_length,
                                    unmasking_num=unmasking_num, pad_id=pad_id,
                                    mask_id=mask_id, device=device)
    if generation_length < 1 or unmasking_num < 1:
        raise ValueError("Generation length and reveal count must be positive")
    if block_size is not None and (block_size < 1 or generation_length % block_size):
        raise ValueError("Block size must be positive and divide the response budget")
    width = generation_length if block_size is None else block_size
    inputs, attention, positions = pack_prompts(prompts, generation_length, pad_id, mask_id, device)
    original_prompt = inputs[:, :-generation_length].clone()
    answer = inputs[:, -generation_length:]
    remaining = torch.ones_like(answer, dtype=torch.bool)
    steps = 0
    for block_start in range(0, generation_length, width):
        block_end = block_start + width
        eligible = torch.zeros_like(remaining)
        eligible[:, block_start:block_end] = True
        for _ in range(math.ceil(width / unmasking_num)):
            # Keep the full masked suffix visible to bidirectional attention,
            # as in the author's MDLM sampler. Restrict only which positions
            # can be committed; completed earlier blocks stay fixed.
            logits = model(input_ids=inputs, attention_mask=attention, position_ids=positions,
                           use_cache=False, logits_to_keep=generation_length).logits
            if logits.shape[:2] != answer.shape:
                raise RuntimeError("Incorrect logit alignment")
            predictions, selected = choose_reveals(logits, remaining & eligible, mask_id, unmasking_num)
            answer[selected] = predictions[selected]
            remaining[selected] = False
            steps += 1
            del logits, predictions, selected
    if remaining.any() or (answer == mask_id).any():
        raise RuntimeError("Unfinished diffusion sequence")
    if not torch.equal(original_prompt, inputs[:, :-generation_length]):
        raise RuntimeError("Decoder changed the prompt")
    return answer.cpu().tolist(), steps


@torch.inference_mode()
def generate_fixed_total(model, prompts, *, total_length, unmasking_num, pad_id, mask_id, device):
    """Prompt + response is exactly total_length for every row, as in PUMA.

    Prompts start at position zero and need no batch padding. The masked suffix
    has a different length per question; completed rows remain unchanged while
    other rows finish. No reference-answer length is used.
    """
    if not isinstance(total_length, int) or isinstance(total_length, bool) or total_length < 1:
        raise ValueError("Total sequence length must be a positive integer")
    if unmasking_num < 1 or not prompts or any(not p or len(p) >= total_length for p in prompts):
        raise ValueError("Every prompt needs at least one response position")
    if any(mask_id in prompt for prompt in prompts):
        raise ValueError("Prompt contains the diffusion mask token")
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    inputs = torch.full((len(prompts), total_length), mask_id, dtype=torch.long, device=device)
    for row, prompt in enumerate(prompts):
        inputs[row, :len(prompt)] = torch.tensor(prompt, device=device)
    prefix_mask = torch.arange(total_length, device=device).unsqueeze(0) < lengths.unsqueeze(1)
    original_prefix = inputs[prefix_mask].clone()
    attention = torch.ones_like(inputs)
    positions = torch.arange(total_length, device=device).unsqueeze(0).expand_as(inputs)
    width = total_length - min(map(len, prompts))
    answer = inputs[:, -width:]
    remaining = ~prefix_mask[:, -width:]
    steps = 0
    for _ in range(math.ceil(width / unmasking_num)):
        logits = model(input_ids=inputs, attention_mask=attention, position_ids=positions,
                       use_cache=False, logits_to_keep=width).logits
        if logits.shape[:2] != answer.shape:
            raise RuntimeError("Incorrect fixed-total logit alignment")
        predictions, selected = choose_reveals(logits, remaining, mask_id, unmasking_num)
        answer[selected] = predictions[selected]
        remaining[selected] = False
        steps += 1
        del logits, predictions, selected
    if remaining.any() or not torch.equal(inputs[prefix_mask], original_prefix):
        raise RuntimeError("Fixed-total decoder left masks or changed the prompt")
    return [row[len(prompt):].tolist() for row, prompt in zip(inputs.cpu(), prompts)], steps


def trim_completion(ids, stop_ids):
    stop = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
    return ids[:stop], stop < len(ids)
