"""The transformer shared by the dense, looped and mixture-of-experts families."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils import checkpoint as activation_checkpoint


def rope_tables(head_dim, seq):
    inverse = 1 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angle = torch.outer(torch.arange(seq).float(), inverse)
    # 🟡 Model.double() promotes already-rounded fp32 tables, not exact fp64 trig.
    return angle.cos(), angle.sin()


def apply_rope(value, cosine, sine):
    length = value.shape[2]
    c = cosine[:length].to(value.dtype)[None, None]
    s = sine[:length].to(value.dtype)[None, None]
    even, odd = value[..., 0::2], value[..., 1::2]
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, args, experts):
        super().__init__()
        self.n1 = nn.LayerNorm(args.d)
        self.n2 = nn.LayerNorm(args.d)
        self.h, self.dk = args.heads, args.d // args.heads
        self.qkv = nn.Linear(args.d, 3 * args.d, bias=False)
        self.o = nn.Linear(args.d, args.d, bias=False)
        self.moe = None
        self.damp = 1 / args.loops if args.damp else 1.0
        if experts > 1:
            from moe_block import MoEFFN
            self.moe = MoEFFN(args.d, args.dff, experts, args.topk, args.dispatch)
        else:
            self.fc1 = nn.Linear(args.d, args.dff)
            self.fc2 = nn.Linear(args.dff, args.d)

    def forward(self, x, cosine=None, sine=None):
        batch, length, width = x.shape
        q, k, v = [
            value.view(batch, length, self.h, self.dk).transpose(1, 2)
            for value in self.qkv(self.n1(x)).chunk(3, -1)
        ]
        if cosine is not None:
            q, k = apply_rope(q, cosine, sine), apply_rope(k, cosine, sine)
        # 🟢 SDPA's default dropout is zero; LayerNorm has no running statistics.
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.damp * self.o(attention.transpose(1, 2).reshape(batch, length, width))
        ff = self.moe(self.n2(x)) if self.moe is not None else self.fc2(
            F.gelu(self.fc1(self.n2(x)))
        )
        return x + self.damp * ff


def _experts_at(args, index):
    """Number of experts in block `index`: args.experts on the MoE positions, otherwise 1."""
    if args.experts > 1 and (index + 1 + args.moe_offset) % args.moe_every == 0:
        return args.experts
    return 1


def _apply_block(layer, h, cosine, sine, recompute):
    """One block application; with `recompute` its activations are rebuilt during backward."""
    if recompute:
        return activation_checkpoint.checkpoint(layer, h, cosine, sine, use_reentrant=False)
    return layer(h, cosine, sine)


def _mean_or(values, default):
    return torch.stack(values).mean() if values else default


class Model(nn.Module):
    def __init__(self, args, vocab, seq):
        super().__init__()
        self.K, self.pos_type, self.loop_norm = args.loops, args.pos, args.loop_norm
        # 🟢 Absent means OFF: pre-existing constructors (the equivalence tests, use_model,
        # the export stub) pass a bare namespace, and OFF is the arithmetic they had.
        self.act_ckpt = bool(getattr(args, "act_ckpt", False))
        # 🟢 Filled by run() under --compile_scope block. A plain list keeps the compiled
        # wrappers out of state_dict and out of the parameter registry; evaluation runs
        # the eager blocks exactly as the model-scope path does today.
        self.compiled_layers = None
        self.emb = nn.Embedding(vocab, args.d)
        if args.pos == "learned":
            self.pos = nn.Embedding(seq, args.d)
        else:
            cosine, sine = rope_tables(args.d // args.heads, seq)
            self.register_buffer("rope_cos", cosine)
            self.register_buffer("rope_sin", sine)
        self.layers = nn.ModuleList([
            Block(args, _experts_at(args, index)) for index in range(args.layers)
        ])
        self.norm = nn.LayerNorm(args.d)
        self.head = nn.Linear(args.d, vocab, bias=False)
        self._init_weights()

        # 🟢 At fixed shapes, init_depth changes scales, not the RNG draw count.
        # A complete warm load overwrites these initialized parameters and buffers.
        # This does not make arbitrary configuration flags inert: damping, head count,
        # normalization placement, and K affect the forward even at identical weights.
        self.init_depth = args.init_depth or args.layers * args.loops
        self._init_residual_outputs(0.02 / math.sqrt(2 * self.init_depth))
        if args.damp_compensate:
            self._compensate_damping(args.loops)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, 0, 0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _init_residual_outputs(self, scale):
        for block in self.layers:
            nn.init.normal_(block.o.weight, 0, scale)
            if block.moe is not None:
                for expert in block.moe.fc2:
                    nn.init.normal_(expert.weight, 0, scale)
            else:
                nn.init.normal_(block.fc2.weight, 0, scale)

    def _compensate_damping(self, loops):
        with torch.no_grad():
            for block in self.layers:
                block.o.weight.mul_(loops)
                outputs = block.moe.fc2 if block.moe is not None else (block.fc2,)
                for output in outputs:
                    output.weight.mul_(loops)
                    if output.bias is not None:
                        output.bias.mul_(loops)

    def forward(self, x):
        h = self.emb(x)
        if self.pos_type == "learned":
            h = h + self.pos(torch.arange(x.shape[1], device=x.device))
            cosine = sine = None
        else:
            cosine, sine = self.rope_cos, self.rope_sin
        aux, z, diagnostics = [], [], []
        # 🟢 One ModuleList, one unrolled graph, one backward, summed gradients from
        # every application. There is no hidden-state reset or detach between passes.
        layers = self.layers
        if self.compiled_layers is not None and self.training:
            layers = self.compiled_layers
        recompute = self.act_ckpt and torch.is_grad_enabled()
        for _ in range(self.K):
            for index, block in enumerate(self.layers):
                h = _apply_block(layers[index], h, cosine, sine, recompute)
                if block.moe is not None:
                    record = block.moe.last
                    # 🟢 The supplied MoEFFN creates new aux/z tensors each call.
                    # Capture each application now, rather than reading only the last
                    # pass. The mean defines regularizer weighting, not gradient averaging.
                    aux.append(record["aux"].clone())
                    z.append(record["z"].clone())
                    diagnostics.append((
                        record["counts"].clone(),
                        record["max_prob_sum"].clone(),
                        record["n_tokens"],
                    ))
            if self.loop_norm == "inside":
                h = self.norm(h)
        if self.loop_norm == "end":
            h = self.norm(h)
        # 🟡 Tiling equivalence is functional at equal weights, not equality of AdamW
        # trajectories after the untied copies receive separate updates.
        zero = h.new_zeros((), dtype=torch.float32)
        return self.head(h), _mean_or(aux, zero), _mean_or(z, zero), tuple(diagnostics)
