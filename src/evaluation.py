"""Held-out accuracy per chain length and the router diagnostics of one model."""
import torch

from metrics import pack_bits

LADDER = [2, 3, 4, 5, 6, 8, 10, 12, 16]


def diagnostic_flags(records, experts, topk, step, gate):
    flags = []
    if not records:
        return flags
    mx = max(row["max_share"] for row in records)
    eff = min(row["effective_experts"] for row in records)
    lift = min(row["prob_lift"] for row in records)
    if topk < experts and topk * mx > 0.80:
        flags.append("HIGH-SLOT-CONCENTRATION")
    if 2 * topk < experts and eff < 2 * topk:
        flags.append("LOW-EFFECTIVE-EXPERT-COUNT")
    if step >= gate and lift < 0.02:
        flags.append("LOW-PROBABILITY-LIFT")
    return flags


def _add_router_counts(totals, diagnostics):
    if totals is None:
        totals = [[torch.zeros_like(c, device="cpu", dtype=torch.float64),
                   0.0, 0] for c, _, _ in diagnostics]
    if len(totals) != len(diagnostics):
        raise ValueError("router application count changed during evaluation")
    for total, (counts, mp_sum, tokens) in zip(totals, diagnostics):
        total[0] += counts.double().cpu()
        total[1] += float(mp_sum)
        total[2] += tokens
    return totals


def _router_records(totals):
    if not totals:
        return []
    from moe_block import summarize_router
    return [summarize_router(*total) for total in totals]


@torch.no_grad()
def evaluate(model, test, manifest, amp_context, device, experts=1, topk=2,
             step=0, gate=0, batch_size=512):
    inputs, labels, lengths = test
    acc = {}
    bits = []
    totals = None
    old_training = model.training
    model.eval()
    row_lengths = lengths.tolist()
    try:
        for level in LADDER:
            indices = [index for index in manifest["row_indices"]
                       if row_lengths[index] == level]
            if not indices:
                raise ValueError(f"missing evaluated level {level}")
            hits = 0
            for start in range(0, len(indices), batch_size):
                idx = torch.tensor(indices[start:start + batch_size], dtype=torch.long)
                xb, yb = inputs[idx].to(device), labels[idx].to(device)
                with amp_context():
                    logits, _, _, diagnostics = model(xb)
                predicted = logits[:, level].argmax(-1)
                correct = predicted.eq(yb).cpu().tolist()
                bits.extend(correct)
                hits += sum(correct)
                if diagnostics:
                    totals = _add_router_counts(totals, diagnostics)
            acc[level] = hits / len(indices)
    finally:
        model.train(old_training)

    records = _router_records(totals)
    router = {
        "per_application": records,
        # 🟡 PAD remains in MoE regularization/diagnostics; masking it is a treatment change.
        "scope": "all test rows, all sequence positions including PAD, per block application",
        "flags": diagnostic_flags(records, experts, topk, step, gate),
        "flag_gate_step": gate,
        "exclusion": False,
    }
    return acc, pack_bits(bits), router
