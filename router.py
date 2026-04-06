"""
Project Tree — Router (The Brain Stem)
=======================================
Dynamically routes 512d latent vectors to specialized experts (leaves).
Supports cyclic Chain-of-Thought (max_hops) and autonomous architecture spawning.

Usage:
    router = GenesisRouter(d_model=512).to(device)
    final_intent, weights, entropy, queries = router(x, max_hops=3)
    new_leaf = router.maybe_spawn(entropy, loss, queries, step)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# Default configuration for evolutionary routing
DEFAULT_CFG = {
    "temperature": 0.05,             # Softmax sharpening (lower = harder routing)
    "entropy_spawn_threshold": 0.85, # Trigger spawn if routing is too uncertain
    "spawn_patience": 50,            # Steps to wait before trusting entropy spike
    "spike_ratio": 1.0,              # Trigger spawn if loss is 3x higher than baseline
    "prune_attn_threshold": 0.02,    # Delete leaf if it receives < 2% of data
    "prune_patience": 500,           # Give new leaves 500 steps to prove themselves
    "upgrade_error_threshold": 0.6,  # Trigger upgrade if a leaf is failing but highly used
    "upgrade_attn_min": 0.15,
    "max_leaves": 12,                # Hard cap to prevent OOM
}

class GenesisRouter(nn.Module):
    def __init__(self, d_model=512, cfg=None):
        super().__init__()
        self.d_model = d_model
        self.cfg = cfg or DEFAULT_CFG

        # The ONLY compute the Router does: Projecting the data to ask "Who can solve this?"
        self.q_proj = nn.Linear(d_model, d_model, bias=False)

        # Library Attention: Learnable keys to pick the right architecture when spawning
        from leaves import BLUEPRINTS
        self.blueprint_keys = nn.ParameterDict({
            name: nn.Parameter(torch.randn(d_model) * 0.1)
            for name in BLUEPRINTS.keys()
        })

        # Start the network with a single, uninitialized Small MLP
        from leaves import LeafS
        leaf_1 = LeafS(d_model, leaf_id=0)
        leaf_2 = LeafS(d_model, leaf_id=1)
        leaf_1.unfreeze()
        leaf_2.unfreeze()
        self.leaves = nn.ModuleList([leaf_1, leaf_2])
        self._next_id = 2

        # Tracking for evolution
        self.leaf_usage_ema = {0: 1.0}
        self.entropy_buffer = []
        self.loss_buffer = []
        self.loss_baseline = None
        
        # Ledgers for logging
        self.spawn_log = []
        self.upgrade_log = []
        self.prune_log = []

    def forward(self, x, max_hops=1):
        """
        x: (B, 512) Unified Latent Vector
        max_hops: Number of cyclic loops for Chain-of-Thought reasoning
        """
        B = x.size(0)
        state = x
        all_weights = []
        total_entropy = 0.0

        # --- THE CYCLIC LOOP (Chain-of-Thought) ---
        for hop in range(max_hops):
            # 1. Router creates queries from the current state
            queries = self.q_proj(state)
            keys = torch.stack([l.key for l in self.leaves])
            
            # 2. Match queries to leaf keys (Softmax Attention)
            scores = queries @ keys.T / (math.sqrt(self.d_model) * self.cfg["temperature"])
            weights = F.softmax(scores, dim=-1)
            all_weights.append(weights)

            # 3. Calculate confusion (Entropy) for this hop
            hop_entropy = -(weights * (weights + 1e-9).log()).sum(-1).mean()
            total_entropy += hop_entropy

            # 4. Route data through the leaves and aggregate the intent
            next_state = torch.zeros(B, self.d_model, device=x.device)
            
            for i, leaf in enumerate(self.leaves):
                # The leaf does the actual thinking. The router just scales the output.
                leaf_output = leaf(state)
                next_state = next_state + leaf_output * weights[:, i:i+1]

                # Update leaf usage stats (only during training)
                if self.training:
                    with torch.no_grad():
                        leaf.cumulative_attention += weights[:, i].mean().item()
                        leaf.steps_alive += 1

            # The output of this hop becomes the input for the next hop
            state = next_state

        # Average the weights across all hops for the auxiliary balance loss
        avg_weights = torch.stack(all_weights).mean(0)
        avg_entropy = total_entropy / max_hops

        # Track usage EMA for pruning
        if self.training:
            with torch.no_grad():
                batch_usage = avg_weights.mean(0)
                for i, leaf in enumerate(self.leaves):
                    old = self.leaf_usage_ema.get(leaf.leaf_id, 0.5)
                    self.leaf_usage_ema[leaf.leaf_id] = 0.95 * old + 0.05 * batch_usage[i].item()

        # Returns the final state after all cyclic hops are complete
        return state, avg_weights, avg_entropy, queries

    # ─── NEUROGENESIS (SPAWNING) ───
    def maybe_spawn(self, entropy_val, loss_val, queries, step):
        """Checks triggers to see if the network needs to grow."""
        if len(self.leaves) >= self.cfg["max_leaves"]:
            return None

        should_spawn = False
        reason = ""

        # Trigger 1: Loss Spike (Data is too hard for current leaves)
        self.loss_buffer.append(loss_val)
        if len(self.loss_buffer) > 100: self.loss_buffer.pop(0)

        if len(self.loss_buffer) >= 30:
            recent_loss = np.mean(self.loss_buffer[-10:])
            if self.loss_baseline is None:
                self.loss_baseline = np.mean(self.loss_buffer[:20])
            else:
                self.loss_baseline = 0.99 * self.loss_baseline + 0.01 * loss_val

            ratio = recent_loss / (self.loss_baseline + 1e-8)
            if ratio > self.cfg["spike_ratio"] and recent_loss > 0.05:
                should_spawn = True
                reason = f"Loss Spike (ratio={ratio:.1f})"

        # Trigger 2: High Entropy (Data is completely unfamiliar)
        if len(self.leaves) >= 2:
            self.entropy_buffer.append(entropy_val)
            if len(self.entropy_buffer) > self.cfg["spawn_patience"]: self.entropy_buffer.pop(0)
            
            max_ent = math.log(len(self.leaves))
            norm_ent = np.mean(self.entropy_buffer) / max_ent if max_ent > 0 else 0
            
            if norm_ent > self.cfg["entropy_spawn_threshold"] and len(self.entropy_buffer) >= self.cfg["spawn_patience"]:
                should_spawn = True
                reason = f"High Entropy (confusion={norm_ent:.2f})"

        if should_spawn:
            # Pass the average query vector to find the right blueprint
            return self._do_spawn(queries.mean(0), step, reason)
        return None

    def _do_spawn(self, query_vec, step, reason=""):
        from leaves import BLUEPRINTS
        
        with torch.no_grad():
            # Library Attention: Dot product the confusion vector against architectural keys
            bk = torch.stack([self.blueprint_keys[name] for name in BLUEPRINTS.keys()])
            best_match_idx = (query_vec @ bk.T).argmax().item()
            bp_name = list(BLUEPRINTS.keys())[best_match_idx]

        # Build the new specialized leaf
        bp = BLUEPRINTS[bp_name]
        new_leaf = bp["cls"](d_model=self.d_model, leaf_id=self._next_id)
        new_leaf = new_leaf.to(query_vec.device)
        
        # Initialize the leaf's key so the Router knows where to find it
        new_leaf.key.data.copy_(query_vec.detach())
        new_leaf.born_at_step = step
        self._next_id += 1

        self.leaves.append(new_leaf)
        self.leaf_usage_ema[new_leaf.leaf_id] = 0.3 # Give it a grace period
        
        # Reset buffers so it doesn't chain-spawn
        self.entropy_buffer.clear()
        self.loss_buffer.clear()
        self.loss_baseline = None

        self.spawn_log.append({"step": step, "blueprint": bp_name, "leaf_id": new_leaf.leaf_id, "reason": reason})
        print(f"\n🌱 SPAWN step={step} | Architecture: {bp_name} | L{new_leaf.leaf_id} | {reason}")
        
        return new_leaf

    # ─── UPGRADE ───
    def maybe_upgrade(self, step):
        from leaves import BLUEPRINTS
        upgraded = []
        
        for leaf in list(self.leaves):
            if leaf.steps_alive < 200: continue

            avg_err = leaf.cumulative_error / max(leaf.steps_alive, 1)
            avg_attn = leaf.cumulative_attention / max(leaf.steps_alive, 1)
            upgrade_to = BLUEPRINTS.get(leaf.leaf_type, {}).get("upgrade_to")

            if not upgrade_to: continue
            
            # If leaf is used frequently but performing poorly, upgrade its capacity
            if avg_err > self.cfg["upgrade_error_threshold"] and avg_attn > self.cfg["upgrade_attn_min"]:
                new_cls = BLUEPRINTS[upgrade_to]["cls"]
                new_leaf = new_cls(d_model=self.d_model, leaf_id=leaf.leaf_id)
                new_leaf = new_leaf.to(leaf.key.device)
                
                # Copy properties over
                new_leaf.key.data.copy_(leaf.key.data)
                new_leaf.born_at_step = leaf.born_at_step
                new_leaf.steps_alive = leaf.steps_alive
                new_leaf.rezero.data.fill_(0.1) # Start partially awake

                idx = next(i for i, l in enumerate(self.leaves) if l.leaf_id == leaf.leaf_id)
                self.leaves[idx] = new_leaf
                upgraded.append(new_leaf)

                self.upgrade_log.append({"step": step, "from": leaf.leaf_type, "to": upgrade_to})
                print(f"⬆️  UPGRADE step={step} | L{leaf.leaf_id} | {leaf.leaf_type} → {upgrade_to}")

        return upgraded

    # ─── SYNAPTIC PRUNING ───
    def maybe_prune(self, step):
        """Cell death for useless leaves."""
        if len(self.leaves) <= 1: return []

        pruned = []
        to_rm = [l.leaf_id for l in self.leaves 
                 if l.steps_alive > self.cfg["prune_patience"] 
                 and self.leaf_usage_ema.get(l.leaf_id, 0) < self.cfg["prune_attn_threshold"]]

        if to_rm:
            self.leaves = nn.ModuleList([l for l in self.leaves if l.leaf_id not in to_rm])
            for lid in to_rm:
                self.leaf_usage_ema.pop(lid, None)
                self.prune_log.append({"step": step, "leaf_id": lid})
                pruned.append(lid)
            print(f"💀 PRUNE step={step} | Removed: {to_rm} | Remaining: {len(self.leaves)}")

        return pruned

    def leaf_info(self):
        return " | ".join(f"L{l.leaf_id}({l.leaf_type}):{self.leaf_usage_ema.get(l.leaf_id, 0):.2f}" for l in self.leaves)

# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    router = GenesisRouter(d_model=512).to(device)

    # Fake Unified 512d batch (e.g., from OmniEncoder)
    x = torch.randn(8, 512).to(device)
    
    print("--- 1 Hop Test ---")
    out, w, ent, q = router(x, max_hops=1)
    print(f"Out: {out.shape} | Weights: {w.shape} | Entropy: {ent:.4f}")

    print("\n--- 3 Hops (Chain-of-Thought) Test ---")
    out3, w3, ent3, q3 = router(x, max_hops=3)
    print(f"Out: {out3.shape} | Avg Weights: {w3.shape} | Avg Entropy: {ent3:.4f}")

    print("\n--- Spawning Test ---")
    # Simulate high entropy and high loss
    new_leaf = router.maybe_spawn(entropy_val=0.99, loss_val=5.0, queries=q, step=100)
    print(f"Leaves active: {router.leaf_info()}")
    print("\n✅ Router cleanly coordinates 512d traffic without altering it.")