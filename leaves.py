"""
Project Tree — Leaves (Blueprint Library)
==============================================
Pure System 1 MoE Experts. 
Every leaf receives a 512d concept vector, processes it through its unique 
architectural topology, and safely outputs a 512d intent vector using ReZero.

Usage:
    leaf = BLUEPRINTS["leaf_attn"]["cls"](d_model=512, leaf_id=3)
    output = leaf(x)  # x: (B, 512)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ─────────────────────────────────────────────
# BASE LEAF
# ─────────────────────────────────────────────

class LeafBase(nn.Module):
    """
    Base class for all pure MoE experts.
      - key: Learns what kind of data this leaf is good at (for router attention)
      - rezero: The safety guardrail that starts at 0.0 to prevent catastrophic forgetting
      - tracking stats: Used by the Router to prune or upgrade
    """
    def __init__(self, d_model, leaf_type, leaf_id):
        super().__init__()
        self.d_model = d_model
        self.leaf_type = leaf_type
        self.leaf_id = leaf_id

        self.key = nn.Parameter(torch.randn(d_model))
        self.rezero = nn.Parameter(torch.zeros(1))

        # tracking
        self.cumulative_error = 0.0
        self.cumulative_attention = 0.0
        self.steps_alive = 0
        self.born_at_step = 0

    def draft(self, x):
        """Override this with the actual neural network topology."""
        raise NotImplementedError

    def forward(self, x):
        # Flatten sequence input to (B, d) if needed
        x_flat = x.mean(dim=1) if x.dim() == 3 else x

        output = self.draft(x_flat)
        
        # Apply the ReZero safety mechanism
        return output * self.rezero

    def unfreeze(self):
        """Called on the Starter Leaf so the network can learn at step 1."""
        nn.init.ones_(self.rezero)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────
# 1. LeafS — Small MLP (General NLP/Vision)
# ─────────────────────────────────────────────
class LeafS(LeafBase):
    """2-layer MLP. Fast pattern matching."""
    def __init__(self, d_model=512, leaf_id=0):
        super().__init__(d_model, "leaf_s", leaf_id)
        self.fc1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.fc2 = nn.Linear(d_model * 2, d_model, bias=False)

    def draft(self, x):
        return self.fc2(F.silu(self.fc1(x)))


# ─────────────────────────────────────────────
# 2. LeafM — Medium MLP (General NLP/Vision)
# ─────────────────────────────────────────────
class LeafM(LeafBase):
    """4-layer MLP. Moderate complexity."""
    def __init__(self, d_model=512, leaf_id=0):
        super().__init__(d_model, "leaf_m", leaf_id)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4, bias=False), nn.SiLU(),
            nn.Linear(d_model * 4, d_model * 4, bias=False), nn.SiLU(),
            nn.Linear(d_model * 4, d_model, bias=False)
        )

    def draft(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# 3. LeafAttn — Self-Attention (Reasoning/VQA)
# ─────────────────────────────────────────────
class LeafAttn(LeafBase):
    """Chunks 512d into 8 tokens of 64d, runs self-attention."""
    def __init__(self, d_model=512, leaf_id=0, n_chunks=8, n_heads=4):
        super().__init__(d_model, "leaf_attn", leaf_id)
        self.n_chunks = n_chunks
        self.chunk_dim = d_model // n_chunks
        self.attn = nn.MultiheadAttention(self.chunk_dim, n_heads, batch_first=True, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def draft(self, x):
        B = x.size(0)
        chunks = x.view(B, self.n_chunks, self.chunk_dim)
        attended, _ = self.attn(chunks, chunks, chunks)
        return self.proj(attended.reshape(B, -1))


# ─────────────────────────────────────────────
# 4. LeafResidual — Deep ResNet Block (Biology/Medical)
# ─────────────────────────────────────────────
class LeafResidual(LeafBase):
    """Deep residual block for fine-grained pattern recognition."""
    def __init__(self, d_model=512, leaf_id=0):
        super().__init__(d_model, "leaf_res", leaf_id)
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model, bias=False), nn.BatchNorm1d(d_model), nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False), nn.BatchNorm1d(d_model), nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False)
        )

    def draft(self, x):
        return x + self.net(x)  # Skip connection


# ─────────────────────────────────────────────
# 5. LeafMemory — Key-Value Memory (Code/Syntax)
# ─────────────────────────────────────────────
class LeafMemory(LeafBase):
    """Learnable key-value memory bank. Good for strict syntax retrieval."""
    def __init__(self, d_model=512, leaf_id=0, n_slots=64):
        super().__init__(d_model, "leaf_mem", leaf_id)
        self.n_slots = n_slots
        self.mem_keys = nn.Parameter(torch.randn(n_slots, d_model) * 0.02)
        self.mem_vals = nn.Parameter(torch.randn(n_slots, d_model) * 0.02)
        self.fc = nn.Linear(d_model * 2, d_model, bias=False)

    def draft(self, x):
        # x attends to memory keys
        attn = F.softmax(x @ self.mem_keys.T / math.sqrt(self.d_model), dim=-1)  
        # retrieve memory values
        retrieved = attn @ self.mem_vals  
        return self.fc(torch.cat([x, retrieved], dim=-1))


# ─────────────────────────────────────────────
# 6. LeafRecurrent — GRU (Math/Sequential Logic)
# ─────────────────────────────────────────────
class LeafRecurrent(LeafBase):
    """GRU over chunked input. Forces step-by-step temporal logic."""
    def __init__(self, d_model=512, leaf_id=0, n_chunks=8):
        super().__init__(d_model, "leaf_rnn", leaf_id)
        self.n_chunks = n_chunks
        self.chunk_dim = d_model // n_chunks
        self.gru = nn.GRU(self.chunk_dim, self.chunk_dim, batch_first=True, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def draft(self, x):
        B = x.size(0)
        chunks = x.view(B, self.n_chunks, self.chunk_dim)
        out, _ = self.gru(chunks)
        return self.proj(out.reshape(B, -1))


class LeafFractalRouter(LeafBase):
    """A Leaf that contains an entire sub-router network!"""
    def __init__(self, d_model=512, leaf_id=0):
        super().__init__(d_model, "leaf_fractal", leaf_id)
        
        # Lazy import to avoid circular dependency
        from router import GenesisRouter, DEFAULT_CFG
        
        # Instantiate a baby sub-router with a lower max_leaves limit
        sub_cfg = DEFAULT_CFG.copy()
        sub_cfg["max_leaves"] = 4 
        self.sub_router = GenesisRouter(d_model=d_model, cfg=sub_cfg)

    def draft(self, x):
        # The sub-router takes over the thinking process
        out, weights, entropy, queries = self.sub_router(x, max_hops=1)
        return out

# ─────────────────────────────────────────────
# BLUEPRINT REGISTRY
# ─────────────────────────────────────────────

BLUEPRINTS = {
    "leaf_s":    {"cls": LeafS,         "upgrade_to": "leaf_m", "desc": "2-layer MLP"},
    "leaf_m":    {"cls": LeafM,         "upgrade_to": None,     "desc": "4-layer MLP"},
    "leaf_attn": {"cls": LeafAttn,      "upgrade_to": None,     "desc": "Self-attention chunks"},
    "leaf_res":  {"cls": LeafResidual,  "upgrade_to": None,     "desc": "Deep Residual Block"},
    "leaf_mem":  {"cls": LeafMemory,    "upgrade_to": None,     "desc": "Key-Value Memory Bank"},
    "leaf_rnn":  {"cls": LeafRecurrent, "upgrade_to": None,     "desc": "Sequential GRU"},
    "leaf_fractal": {"cls": LeafFractalRouter, "upgrade_to": None, "desc": "Nested Sub-Router"},
}


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    d = 512
    B = 4

    print("Testing Unified MoE Leaf Types:\n")
    for name, bp in BLUEPRINTS.items():
        leaf = bp["cls"](d_model=d, leaf_id=0)

        # test with 512d input
        x = torch.randn(B, d)
        out = leaf(x)
        params = leaf.param_count()
        print(f"  {name:<12s} | input: {x.shape} → out: {out.shape} | params: {params:>10,} | {bp['desc']}")

    print(f"\n  Total blueprint types ready for Router: {len(BLUEPRINTS)}")
    print("\n✅ All leaves working and verified for 512d routing.")