"""Fixed random-mask validation on the original, excluded TinyGSM holdout."""
import time
import torch
import torch.distributed as dist
from puma_adapter import gathered, random_mask, puma_loss
from mdlm_trainer import AuditedCollator


@torch.inference_mode()
def validate_loss(model, tokenizer, rows, device, seed, step):
    start = time.monotonic()
    rank, world = dist.get_rank(), dist.get_world_size()
    collator = AuditedCollator(tokenizer, padding="max_length", max_length=512)
    generator = torch.Generator().manual_seed(seed + rank)
    local_rows = rows[rank::world]
    totals = dict(examples=0, loss_sum=0., content_nll_sum=0., content_masked_tokens=0,
                  padding_nll_sum=0., padding_masked_tokens=0)
    for offset in range(0, len(local_rows), 8):
        batch = collator([{k: r[k] for k in ("input_ids", "labels")}
                          for r in local_rows[offset:offset+8]])
        # Independent CPU generator: identical validation masks at every step,
        # with no changes to any training RNG stream.
        xt = random_mask(batch["input_ids"], batch["labels"] == -100,
                         tokenizer.mask_token_id, generator=generator).to(device)
        clean = batch["input_ids"].to(device)
        masked = xt == tokenizer.mask_token_id
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(input_ids=xt, use_cache=False)
            loss, nll = puma_loss(output.logits, clean, masked)
        content = masked & (clean != tokenizer.pad_token_id)
        padding = masked & (clean == tokenizer.pad_token_id)
        totals["examples"] += len(clean)
        totals["loss_sum"] += float(loss)*len(clean)
        totals["content_nll_sum"] += float(nll[content].sum())
        totals["content_masked_tokens"] += int(content.sum())
        totals["padding_nll_sum"] += float(nll[padding].sum())
        totals["padding_masked_tokens"] += int(padding.sum())
    all_totals = gathered(totals)
    combined = {key: sum(row[key] for row in all_totals) for key in totals}
    assert combined["examples"] == len(rows)
    return dict(step=step, split="TinyGSM frozen holdout", examples=len(rows),
                mean_masked_nll=combined["loss_sum"]/len(rows),
                content_masked_nll=combined["content_nll_sum"]/max(1, combined["content_masked_tokens"]),
                padding_masked_nll=combined["padding_nll_sum"]/max(1, combined["padding_masked_tokens"]),
                elapsed_seconds=time.monotonic()-start, corruption_seed=seed,
                normalization="mean per-sequence masked-token NLL", **{
                    k: combined[k] for k in ("content_masked_tokens", "padding_masked_tokens")})
