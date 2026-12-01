from typing import List, Tuple, Optional
from torch.utils.data import DataLoader
import torch
import math

# -----------------------------------------
# helper function
# -----------------------------------------

class SequenceStream:
    """Read exact numbers of rows without discarding a loader batch's tail."""

    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)
        self.pending = None
        self.offset = 0

    def take(self, n):
        if n <= 0:
            raise ValueError("A sequence request must be positive")
        labels_out, masks_out = [], []
        remaining = n
        while remaining:
            if self.pending is None:
                try:
                    batch = next(self.iterator)
                except StopIteration:
                    self.iterator = iter(self.loader)
                    try:
                        batch = next(self.iterator)
                    except StopIteration:
                        raise ValueError("Progressive training requires a nonempty loader") from None
                labels, masks = batch['labels'], batch['prompt_mask']
                if labels.ndim == 1:
                    labels, masks = labels.unsqueeze(0), masks.unsqueeze(0)
                if labels.shape[0] == 0:
                    raise ValueError("Progressive training received an empty batch")
                self.pending = labels, masks
                self.offset = 0
            labels, masks = self.pending
            count = min(remaining, labels.shape[0] - self.offset)
            end = self.offset + count
            labels_out.append(labels[self.offset:end])
            masks_out.append(masks[self.offset:end])
            remaining -= count
            self.offset = end
            if end == labels.shape[0]:
                self.pending = None
        return torch.cat(labels_out), torch.cat(masks_out)


@torch.no_grad()
def reveal_scores(log_probs: torch.Tensor, x0: torch.Tensor, score_type: str = "confidence") -> torch.Tensor:
    """Score positions from normalized log probabilities; larger reveals first.

    GT-margin is p(x0) - max_{v != x0} p(v), including negative margins.
    Top-2 is sufficient to exclude the true token without copying a B x L x V
    probability tensor. Exponentiation/subtraction use float32 for AMP inputs.
    Confidence retains the original log-probability score.
    Correct-confidence keeps that score only where argmax predicts x0; other
    positions receive -inf and are ineligible for a progressive reveal.
    """
    if score_type == "confidence":
        return log_probs.max(dim=-1).values
    if score_type == "correct_confidence":
        if log_probs.shape[:-1] != x0.shape:
            raise ValueError("Correct-confidence needs matching token shapes")
        confidence, prediction = log_probs.max(dim=-1)
        return confidence.masked_fill(prediction != x0, float('-inf'))
    if score_type != "gt_margin":
        raise ValueError(f"Unknown reveal_score: {score_type}")
    if log_probs.shape[:-1] != x0.shape or log_probs.shape[-1] < 2:
        raise ValueError("GT-margin needs matching token shapes and at least two vocabulary entries")
    top_values, top_ids = log_probs.topk(2, dim=-1)
    other_log_prob = torch.where(top_ids[..., 0] == x0, top_values[..., 1], top_values[..., 0])
    true_log_prob = log_probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    return true_log_prob.float().exp() - other_log_prob.float().exp()


def validate_reveal_settings(score_type, mode, confidence_threshold, gt_margin_threshold):
    if score_type not in ("confidence", "gt_margin", "correct_confidence"):
        raise ValueError(f"Unknown reveal_score: {score_type}")
    if mode not in ("standard", "confidence_collapse", "gt_margin_collapse"):
        raise ValueError(f"Unknown progressive mode: {mode}")
    if mode == "confidence_collapse":
        if score_type not in ("confidence", "correct_confidence"):
            raise ValueError("Confidence collapse requires confidence or correct_confidence scores")
        if confidence_threshold is None or not 0 < confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in (0, 1]")
    if mode == "gt_margin_collapse":
        if score_type != "gt_margin":
            raise ValueError("gt_margin_collapse requires reveal_score=gt_margin")
        if gt_margin_threshold is None or not -1 <= gt_margin_threshold <= 1:
            raise ValueError("gt_margin_threshold must be in [-1, 1]")

def mdm_loss_fn(log_probs: torch.Tensor, x0: torch.Tensor, xt: torch.Tensor, mask_id: int, prompt_mask: torch.Tensor, arm_init: bool = False) -> torch.Tensor:
    """
    compute the MDM (reweighted) loss with the given probs 
    the progessive masking strategy requires log probs, so we cannot use the CE loss directly
    """
    B, L, V = log_probs.shape
    masked = (xt == mask_id)

    if arm_init:
        masked = masked[:, 1:]
        x0 = x0[:, 1:]
        log_probs = log_probs[:, :-1, :]
        prompt_mask = prompt_mask[:, 1:]
        L = L - 1

    L_eff = L - prompt_mask.sum(dim=1, keepdim=True)
    num_mask = masked.sum(dim=1, keepdim=True).clamp_min(1).float()

    if masked.sum().item() == 0:
        return log_probs.sum() * 0.0
    
    # compute the likelihood w.r.t. the true positions
    nll = -log_probs.gather(dim = -1, index = x0.unsqueeze(-1)).squeeze(-1)
    per_seq_loss = (nll * masked).sum(dim = 1, keepdim=True)

    # calculate the weights per seq
    return (per_seq_loss / num_mask).sum() / B

def num_stages_from_token_quota(K: int, reference_length: int) -> int:
    """Convert nominal tokens per stage into the internal number of stages."""
    if K <= 0:
        raise ValueError(f"K must be positive, got {K}")
    if reference_length <= 0:
        raise ValueError(f"reference_length must be positive, got {reference_length}")
    return max(1, math.floor(reference_length / K + 0.5))


def build_intervals(num_stages: int) -> List[Tuple[float, float]]:
    """
    Build ``num_stages`` ratio intervals spanning [0, 1].
    Each interval is [j / num_stages, (j + 1) / num_stages], and we sample
    ratio ~ Uniform([lo, hi)).
    """
    if num_stages <= 0:
        return []
    return [(j / num_stages, (j + 1) / num_stages) for j in range(num_stages)]


def stage_initialize(B: int, num_stages: int, device: torch.device) -> torch.Tensor:
    """
    Initialize stage indices across a batch.
    """
    base = torch.arange(num_stages, device=device)
    repeats = math.ceil(B / num_stages)
    stages = base.repeat(repeats)[:B]
    return stages[torch.randperm(B, device=device)]


def unmask_from_scores(scores: torch.Tensor, num_unmask: torch.Tensor, x0: torch.Tensor, xt_format: torch.Tensor) -> torch.Tensor:
    """
    unmask the tokens from the scores, both used at the batch update & refill
    """
    B = scores.shape[0]
    # A strict correctness gate may leave fewer eligible positions than the
    # quota, including none. Never fill that shortfall with -inf-ranked tokens.
    num_unmask = torch.minimum(num_unmask, torch.isfinite(scores).sum(dim=1))
    k_max = int(num_unmask.max().item())
    new_xt = xt_format.clone()
    if k_max > 0:
        _, topk_idx = scores.topk(k = k_max, dim = 1, largest = True) # [B, k_max]
        arange_k = torch.arange(k_max, device=scores.device).unsqueeze(0).expand(B, k_max) # [B, k_max], indexing helper
        unmask_idx = (arange_k < num_unmask.unsqueeze(1)) # the actual indices to unmask

        # get the unmasking positions
        rows = torch.arange(B, device=scores.device).unsqueeze(1).expand(B, k_max) # [B, k_max]
        flat_r = rows[unmask_idx] # [B*k_max]
        flat_c = topk_idx[unmask_idx] # [B*k_max]
        new_xt[flat_r, flat_c] = x0[flat_r, flat_c]

    return new_xt

# -----------------------------------------
# phased masking class
# -----------------------------------------

class PhasedMasking:
    """
    our progressive unmasking strategy:
        * K is the nominal number of tokens unmasked per stage at reference_length
        * num_stages is round(reference_length / K), using half-up rounding
        * sample target (#unmasked ratio) from the next interval
        * convert the ratio to the number of unmasked tokens as 
            num_unmask_i = round(L_eff * ratio_i)
        * reveal the top-k positions with the highest configured reveal score
        * if a seq goes through all stages, we refill it with a new sequence from the train loader

    K is nominal: prompt scaling, target rounding, stochastic interval sampling, and
    confidence collapse can change the number of tokens actually revealed in a step.

    mask_schedule (optional, added for condition E) replaces the K-based stages with a
    fixed sequence of mask counts out of reference_length target tokens, e.g.
    [512, 384, 256, 128]. Each count is rescaled to the sequence's L_eff, so every chain
    visits exactly these states (no interval sampling); K is then unused. It requires
    mode=standard. random_tie_break breaks exact score ties uniformly at random instead
    of by topk order. Both default to off, which leaves the original behavior unchanged.
    """

    def __init__(self, train_loader: DataLoader, batch_size: int, mask_id: int, K: int, device: torch.device, L: int, mode: str = "standard", confidence_threshold: Optional[float] = None, eos_id: Optional[int] = None, reference_length: Optional[int] = None, reveal_score: str = "confidence", gt_margin_threshold: Optional[float] = None, mask_schedule: Optional[List[int]] = None, random_tie_break: bool = False):
        if reference_length is None:
            raise ValueError("reference_length must be configured explicitly")
        self.mask_schedule = None if mask_schedule is None else [int(m) for m in mask_schedule]
        self.random_tie_break = random_tie_break
        if self.mask_schedule is not None:
            m = self.mask_schedule
            if mode != "standard":
                raise ValueError("mask_schedule fixes the reveal counts; use mode=standard")
            if m[0] != reference_length or not all(a > b > 0 for a, b in zip(m, m[1:])):
                raise ValueError(f"mask_schedule must start at reference_length and strictly decrease to > 0, got {m}")
        self.train_loader = train_loader
        self.batch_size = batch_size
        self.mask_id = mask_id
        self.device = device
        self.L = L
        self.reference_length = reference_length
        self.mode = mode
        self.eos_id = eos_id
        self.confidence_threshold = confidence_threshold
        validate_reveal_settings(reveal_score, mode, confidence_threshold, gt_margin_threshold)
        self.reveal_score = reveal_score
        self.gt_margin_threshold = gt_margin_threshold

        self._configure_stage_partition(K)

        # state: variable used for training
        B = self.batch_size
        self.state = dict(
            t = 0, # time step
            stage = stage_initialize(B, self.num_stages, device),
            prompt_mask = torch.zeros(B, L, dtype = torch.bool, device=device), # prompt mask
            L_eff = torch.zeros(B, dtype = torch.long, device=device), # per-seq effective length
            eos_mask = torch.zeros(B, L, dtype = torch.bool, device=device), # EOS mask
            L_eos = torch.zeros(B, dtype = torch.long, device=device) # per-seq EOS length
        )

        self._reset_iter()
        self._initialize_pool() # very first training batch

    def _reset_iter(self):
        self._sequence_stream = SequenceStream(self.train_loader)

    def reset_loader_iter(self):
        self._reset_iter()
    
    def current_batch(self) -> torch.Tensor:
        return self.xt

    def _configure_stage_partition(self, K: int):
        self.K = K
        if self.mask_schedule is not None:
            # degenerate intervals [r, r]: the unmasked ratio of stage j is exactly 1 - m_j / reference_length
            self.num_stages = len(self.mask_schedule)
            self.intervals = [(1 - m / self.reference_length,) * 2 for m in self.mask_schedule]
        else:
            self.num_stages = num_stages_from_token_quota(K, self.reference_length)
            self.intervals = build_intervals(self.num_stages)
        self.lower = torch.tensor([a for (a,b) in self.intervals], device=self.device, dtype=torch.float)
        self.upper = torch.tensor([b for (a,b) in self.intervals], device=self.device, dtype=torch.float)
    
    def update_k(self, new_k: int):
        """
        Update the token quota and corresponding internal stage partition.
        """
        self._configure_stage_partition(new_k)
        self.state['stage'].remainder_(self.num_stages)

    def _sample_ratio(self, stages: torch.Tensor) -> torch.Tensor:
        """
        sample the ratio from the next interval
        return: [n] float in [lo, hi)
        """
        lo = self.lower.index_select(0, stages)  # [n] float
        hi = self.upper.index_select(0, stages)  # [n] float
        ratio = lo + torch.rand_like(lo) * (hi - lo)   # [n] float in [lo, hi)
        return ratio

    def _sample_target_unmasked(self, ratio: torch.Tensor, L_eff: torch.Tensor) -> torch.Tensor:
        """
        sample the target #unmasked ratio from the next interval
        return: [n] long, the number of unmasked tokens
        """
        num_unmask = torch.round(ratio * L_eff.float()).long()  # [n]
        num_unmask = torch.minimum(num_unmask, (L_eff - 1).clamp_min(1)) # [n]
        return num_unmask

    def calculate_stage(self, xt: torch.Tensor) -> torch.Tensor:
        """
        Calculate the internal stage based on the current unmasked ratio.
        """
        current_unmask = (~ self.state['prompt_mask'] & (xt != self.mask_id)).sum(dim=1).long()
        ratio = current_unmask.float() / self.state['L_eff'].clamp_min(1).float()
        boundaries = self.upper[ : -1]
        stage = torch.bucketize(ratio, boundaries)
        return stage.clamp_(0, self.num_stages - 1).long()
        

    @torch.no_grad()
    def _refill_pool(self, n: int, stages: torch.Tensor):
        """
        initialize the pool of sequences
         * used at the very first training batch and refill
         * for the first step, n = B, for the refill, n = n_new
        """
        L, device = self.L, self.device
        new_x0, new_masks = self._get_new_seq(n)

        # per-seq effective length (# non-prompt tokens)
        new_L_eff = (~new_masks).sum(dim = 1).long() # [n]
        ratio = self._sample_ratio(stages) # [n]
        u0 = self._sample_target_unmasked(ratio, new_L_eff) # [n]

        # contstruct xt, while maintaining prompts
        new_xt = torch.full_like(new_x0, self.mask_id)
        new_xt = torch.where(new_masks, new_x0, new_xt)
        k_max = int(u0.max().item())
        if k_max > 0:
            # the score is random for the first step, setting -inf for prompt positions
            rand_score = torch.rand(n , L, device=device, dtype=torch.float)
            rand_score = torch.where(new_masks, torch.finfo(rand_score.dtype).min, rand_score)
            new_xt = unmask_from_scores(rand_score, u0, new_x0, new_xt)

        return new_x0, new_xt, new_masks, new_L_eff

    @torch.no_grad()
    def _initialize_pool(self):
        """
        initialize the pool of sequences
        """
        B = self.batch_size
        stages = self.state['stage']
        new_x0, new_xt, new_masks, new_L_eff = self._refill_pool(B, stages)
        self.x0 = new_x0
        self.xt = new_xt
        self.state['prompt_mask'] = new_masks
        self.state['L_eff'] = new_L_eff


    @torch.no_grad()
    def _get_new_seq(self, n : int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        get new sequences from the trainloader, 
        returns: x0 (n, L), prompt_mask (n, L)
        """
        labels, masks = self._sequence_stream.take(n)
        return labels.to(self.device), masks.to(self.device)

    @torch.no_grad()
    def update_with_logits(self, log_probs: torch.Tensor, arm_init: bool = False):
        """
        build the next batch of sequences following our method
        """
        B, L, V = log_probs.shape
        device = self.device

        # stage indices for the current update
        next_stage = (self.state['stage'] + 1) % self.num_stages
        replace_on_wrap = (next_stage == 0)

        mask_idx = (self.xt == self.mask_id) # [B, L]
        assert not (mask_idx & self.state['prompt_mask']).any(), "prompt positions should not be masked"

        ratio = self._sample_ratio(next_stage) # [B]
        num_unmask = self._sample_target_unmasked(ratio, self.state['L_eff'])
        current_num_unmask = (~mask_idx & ~self.state['prompt_mask']).sum(dim=1).long()
        to_reveal = (num_unmask - current_num_unmask).clamp_min(0) # the number of actual tokens to reveal

        # don't perform a scheduled reveal on a chain that is about to be replaced
        to_reveal = torch.where(replace_on_wrap, torch.zeros_like(to_reveal), to_reveal)

        # ARM-initialized models predict token t from logits at t-1, as in the loss.
        if arm_init:
            scores = torch.full((B, L), float('-inf'), device=device, dtype=torch.float32)
            scores[:, 1:] = reveal_scores(log_probs[:, :-1], self.x0[:, 1:], self.reveal_score)
        else:
            scores = reveal_scores(log_probs, self.x0, self.reveal_score)

        # progressive unmasking
        k_max = int(to_reveal.max().item())
        xt = self.xt
        if k_max > 0:
            score_conf = scores.masked_fill(~mask_idx, float('-inf'))
            if self.random_tie_break:
                # break exact score ties uniformly at random instead of by topk order
                score_conf = score_conf + 1e-6 * torch.rand_like(score_conf)
            xt = unmask_from_scores(score_conf, to_reveal, self.x0, self.xt)

        if self.mode in ("confidence_collapse", "gt_margin_collapse"):
            tau = math.log(self.confidence_threshold) if self.mode == "confidence_collapse" else self.gt_margin_threshold
            update_unmask = (scores > tau) & (xt == self.mask_id) & (~ self.state['prompt_mask'])
            xt = torch.where(update_unmask, self.x0, xt)

            # re-calculate the stage after confidence-based fast-forwarding
            inferred_stage = self.calculate_stage(xt)
            # With a correctness gate, sparse/zero eligible predictions must
            # not rewind the stage indefinitely. Preserve the scheduled clock
            # and allow collapse to advance it; normal stage wraps still refill.
            next_stage = (torch.maximum(next_stage, inferred_stage)
                          if self.reveal_score == "correct_confidence" else inferred_stage)

        # Confidence collapse can reveal the final masked token before stage wrap.
        # Replace such chains now so the next loss never receives a clean sequence.
        fully_unmasked = ~((xt == self.mask_id) & (~self.state['prompt_mask'])).any(dim=1)
        replace = replace_on_wrap | fully_unmasked

        self.xt = xt
        self.state['stage'] = next_stage

        
        # if a seq goes through all stages, we refill
        n_new = int(replace.sum().item())
        if n_new > 0:
            idx = replace.nonzero(as_tuple = False).squeeze(1) # [n_new]
            stages = torch.zeros(n_new, device=device, dtype=torch.long)
            new_x0, new_xt, new_masks, new_L_eff = self._refill_pool(n_new, stages)
            self.x0[idx] = new_x0
            self.xt[idx] = new_xt
            self.state['prompt_mask'][idx] = new_masks
            self.state['L_eff'][idx] = new_L_eff
            self.state['stage'][idx] = 0

        self.state['t'] += 1 # update the time step
