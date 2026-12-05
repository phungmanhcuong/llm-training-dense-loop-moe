import torch
from torch import nn
from torch.nn import functional as F


def aux_bounds(E, k):
    if type(E) is not int or type(k) is not int or not 1 <= k <= E:
        raise ValueError("require integer 1 <= k <= E")
    # 🔴 E/[k(E-k+1)] is a construction, not a lower bound. At E=2,k=1,
    #    probabilities (.51,.49),(.51,.49),(.51,.49),(.01,.99) give aux=.885.
    #    Do not label a reference value an analytic range.
    #
    # 🟢 A conservative enclosure is [0,E/k]: f_i and P_i are nonnegative,
    #    each expert occupies at most one of k distinct slots per token, so
    #    f_i <= 1/k, and sum(P_i)=1. No unproved positive floor is asserted.
    #    At k=E, counting SELECTED slots gives f_i=1/E, including zero-weight
    #    slots under softmax underflow, so aux=1 up to floating-point roundoff.
    return (1.0, 1.0) if k == E else (0.0, E / k)


def sink_reference(E, k):
    if not 1 <= k <= E:
        raise ValueError("require 1 <= k <= E")
    # 🟡 This is the limit of the k-1-sink construction, not an optimization certificate.
    #    Aux below 1 does not prove a sink exists: the strict k=1 example above has none.
    return E / (k * (E - k + 1))


def summarize_router(counts, max_probability_sum, token_count):
    counts = counts.detach().double().cpu()
    total = float(counts.sum())
    if token_count <= 0 or total <= 0:
        raise ValueError("empty router diagnostic")
    shares = counts / total
    entropy = -(shares * shares.clamp_min(torch.finfo(shares.dtype).tiny).log()).sum()
    E = counts.numel()
    mp = float(max_probability_sum) / token_count
    return {
        "max_share": float(shares.max()),
        "min_share": float(shares.min()),
        "dead": int((shares < 0.01).sum()),
        "effective_experts": float(entropy.exp()),
        "max_prob": mp,
        "uniform_prob": 1 / E,
        "prob_lift": (mp - 1 / E) / (1 - 1 / E) if E > 1 else 1.0,
        "n_tokens": token_count,
        "counts": counts.tolist(),
    }


class MoEFFN(nn.Module):
    def __init__(self, d, ff, experts=8, topk=2, dispatch="static"):
        super().__init__()
        if not 1 <= topk <= experts:
            raise ValueError("topk must be in [1, experts]")
        if dispatch not in {"static", "sparse_eager"}:
            raise ValueError("unknown dispatch backend")
        self.E, self.k, self.d, self.ff = experts, topk, d, ff
        self.dispatch = dispatch
        # 🟢 Names and registration order are retained for existing model tensors.
        self.router = nn.Linear(d, experts, bias=False)
        self.fc1 = nn.ModuleList(nn.Linear(d, ff) for _ in range(experts))
        self.fc2 = nn.ModuleList(nn.Linear(ff, d) for _ in range(experts))
        self.last = {}

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        N = flat.shape[0]
        with torch.autocast(flat.device.type, enabled=False):
            # 🟢 Disabling autocast is essential: casting inputs alone does not stop
            #    autocast's F.linear policy. Preserve double precision for numerical tests.
            dtype = torch.promote_types(
                torch.promote_types(flat.dtype, self.router.weight.dtype), torch.float32
            )
            logits = F.linear(flat.to(dtype), self.router.weight.to(dtype))
            probs = logits.softmax(-1)
            topv, topi = probs.topk(self.k, dim=-1)
            gates = topv / topv.sum(-1, keepdim=True)

        # 🔴 Counts describe selected slots, not strictly positive mixture weights.
        #    Counting w>0 made the k=E identity false under softmax underflow.
        #    scatter has fixed output size; there is no nonzero(), boolean gather,
        #    GPU scalar conversion, or data-dependent Python branch on the static path.
        selection = torch.zeros_like(probs).scatter(
            1, topi, torch.ones_like(topv)
        )
        weights = torch.zeros_like(probs).scatter(1, topi, gates)
        counts = selection.sum(0)
        out = torch.zeros_like(flat)

        if self.dispatch == "static":
            # 🔴 Graph-safe reference dispatch: every expert receives [N,D] every time,
            #    and a fixed-shape gate mask combines outputs. Empty experts execute too.
            #    Merely deleting `if not sel.any()` while retaining flat[hit] is NOT a fix.
            #
            # 🟡 This removes the two source-level CUDA-graph blockers, NOT the E/k FLOP
            #    penalty. For D, all 16 FFNs execute instead of about 2 per token. It can
            #    also use more activation memory and changes idle-expert optimizer behavior
            #    from absent gradients to zero gradients. Do not silently hot-swap it into
            #    historical runs or claim a speedup from inspection.
            #
            #    A production sparse graph-safe backend needs device-side packing into
            #    fixed allocated buffers, device-resident expert offsets/counts, and
            #    grouped-GEMM forward AND backward kernels consuming those counts without
            #    host reads. Capacity must cover all N tokens/expert, or overflow must be
            #    handled losslessly; a usual capacity-factor drop changes this experiment.
            #    Neither grouped-GEMM performance nor CUDA capture is established here.
            for expert in range(self.E):
                value = self.fc2[expert](F.gelu(self.fc1[expert](flat)))
                weighted = value * weights[:, expert:expert + 1].to(value.dtype)
                out = out + weighted.to(out.dtype)
        else:
            # 🟡 Deliberately eager reference for parity/performance measurements only.
            #    This path is sparse and lossless but NOT CUDA-graph safe.
            for expert in range(self.E):
                hit = weights[:, expert] > 0
                if not hit.any():
                    continue
                value = self.fc2[expert](F.gelu(self.fc1[expert](flat[hit])))
                out[hit] += (
                    value * weights[hit, expert:expert + 1].to(value.dtype)
                ).to(out.dtype)

        aux = self.E * ((counts / (N * self.k)) * probs.mean(0)).sum()
        z = logits.logsumexp(-1).square().mean()
        # 🟡 k=1 renormalization makes the selected gate exactly one. Away from ties,
        #    task loss then supplies no router gradient; aux/z still do. Do not interpret
        #    top-1 and top-2 as differing only in active FLOPs.
        self.last = {
            "aux": aux,
            "z": z,
            "counts": counts.detach(),
            "shares": (counts / (N * self.k)).detach(),
            "max_prob": probs.max(-1).values.mean().detach(),
            "max_prob_sum": probs.max(-1).values.sum().detach(),
            "n_tokens": N,
            "logits_dtype": logits.dtype,
        }
        return out.reshape(B, T, D)

    def stats(self):
        return summarize_router(
            self.last["counts"],
            self.last["max_prob_sum"],
            self.last["n_tokens"],
        )
