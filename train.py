"""
Project Tree — Mission Control (Training & Eval)
==================================================
Runs the evolutionary curriculum, logs to Weights & Biases, 
saves topological states for animation, and generates evaluation graphs.

Run:
    pip install wandb matplotlib
    wandb login
    python train.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time, json, math, os
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import wandb
from tqdm import tqdm

from prepare_data import TreeOmniDataset, TREE_CONFIGS
from encoders import TreeEncoder
from router import GenesisRouter, DEFAULT_CFG
from decoders import GenesisDecoders

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
TRAIN_CFG = {
    "project_name": "Project-Tree",
    "lr_router": 1e-3,
    "lr_leaves": 3e-4,
    "lr_decoders": 3e-4,
    "batch_size": 32,
    "grad_clip": 1.0,
    "max_hops": 3, # Chain of thought depth
    
    # Curriculum: Start easy (Vision/Text), end hard (Math/Code/VQA)
    "phases": [
        {"name": "Phase_1_Basic", "steps": 2000, "tasks": ["cifar100", "ag_news"]},
        {"name": "Phase_2_Logic", "steps": 2000, "tasks": ["cifar100", "ag_news", "sst2", "stsb"]},
        {"name": "Phase_3_Cross", "steps": 3000, "tasks": ["cifar100", "ag_news", "stsb", "flickr30k", "beans"]},
        {"name": "Phase_4_Omni",  "steps": 3000, "tasks": ["cifar100", "ag_news", "stsb", "flickr30k", "beans", "gsm8k", "mbpp", "aokvqa"]},
    ],

    "log_every": 20,
    "save_every": 1000,
    "save_dir": "tree_checkpoints",
}

# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def fmt_params(n):
    if n >= 1e9: return f"{n/1e9:.2f}B"
    if n >= 1e6: return f"{n/1e6:.2f}M"
    if n >= 1e3: return f"{n/1e3:.1f}K"
    return str(n)

def gpu_mem_stats():
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mb": torch.cuda.memory_allocated() / 1e6,
        "reserved_mb": torch.cuda.memory_reserved() / 1e6,
        "peak_mb": torch.cuda.max_memory_allocated() / 1e6,
    }

# ─────────────────────────────────────────────
# TOPOLOGY SNAPSHOT (For Animation)
# ─────────────────────────────────────────────
def capture_topology(router, prefix="Root"):
    """Recursively maps the tree to save state for D3.js or NetworkX animations later."""
    nodes = []
    for leaf in router.leaves:
        node_id = f"{prefix}_L{leaf.leaf_id}"
        usage = router.leaf_usage_ema.get(leaf.leaf_id, 0.0)
        
        # Check if this leaf is actually a Fractal Sub-Router!
        if getattr(leaf, "leaf_type", "") == "leaf_fractal":
            sub_nodes = capture_topology(leaf.sub_router, prefix=node_id)
            nodes.append({"id": node_id, "type": "Router", "usage": usage, "children": sub_nodes})
        else:
            nodes.append({"id": node_id, "type": leaf.leaf_type, "usage": usage})
    return nodes

# ─────────────────────────────────────────────
# DATA SAMPLER
# ─────────────────────────────────────────────
class TaskSampler:
    """Samples batches and encodes them into 512D Latent Space on the fly."""
    def __init__(self, dataset, encoder, batch_size, device):
        self.dataset = dataset
        self.encoder = encoder
        self.batch_size = batch_size
        self.device = device
        
        self.task_indices = defaultdict(list)
        for i, sample in enumerate(self.dataset.samples):
            self.task_indices[sample["task_name"]].append(i)

    def sample_batch(self, active_tasks):
        per_task = max(1, self.batch_size // len(active_tasks))
        samples = []
        for task in active_tasks:
            if task not in self.task_indices: continue
            indices = self.task_indices[task]
            chosen = np.random.choice(indices, size=min(per_task, len(indices)), replace=True)
            samples.extend([self.dataset.samples[idx] for idx in chosen])
            
        if not samples: return None
        return self._encode_samples(samples)

    def _encode_samples(self, samples):
        embs, labels, tasks, modalities = [], [], [], []
        for s in samples:
            try:
                # 1. Ask the Unified Encoder for the 512d representation
                enc_out = self.encoder.encode_batch(s, s["modality"])
                embs.append(enc_out["cls"].squeeze(0))
                
                # 2. Format labels properly
                if "seq" in s["modality"]:
                    labels.append(s["target_text"]) # Text targets
                else:
                    labels.append(s["label"]) # Numeric targets
                    
                tasks.append(s["task_name"])
                modalities.append(s["modality"])
            except Exception:
                continue
                
        if not embs: return None
        return {
            "embeddings": torch.stack(embs).to(self.device),
            "labels": labels,
            "tasks": tasks,
            "modalities": modalities
        }

# ─────────────────────────────────────────────
# EVALUATION LOOP
# ─────────────────────────────────────────────
def evaluate(router, decoders, sampler, eval_tasks, steps=50):
    """Runs the network in eval mode and computes metrics."""
    router.eval()
    decoders.eval()
    
    metrics = defaultdict(list)
    
    with torch.no_grad():
        for _ in range(steps):
            batch = sampler.sample_batch(eval_tasks)
            if not batch: continue
            
            # Forward pass (3 Hops)
            out, weights, entropy, queries = router(batch["embeddings"], max_hops=TRAIN_CFG["max_hops"])
            
            # Decoder Loss
            for i, (task, modality, label) in enumerate(zip(batch["tasks"], batch["modalities"], batch["labels"])):
                intent = out[i].unsqueeze(0)
                loss, mets = decoders.compute_loss(intent, {"label": [label]}, task, modality)
                
                if "acc" in mets: metrics[f"{task}_acc"].append(mets["acc"])
                metrics[f"{task}_loss"].append(loss.item())

    # Average results
    final_metrics = {k: np.mean(v) for k, v in metrics.items() if v}
    router.train()
    decoders.train()
    return final_metrics

# ─────────────────────────────────────────────
# PLOTTING UTILS
# ─────────────────────────────────────────────
def save_training_graphs(history, save_dir):
    """Generates local PNGs of the training curves."""
    steps = history["step"]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    
    axes[0, 0].plot(steps, history["loss"], color='#2196F3', linewidth=1.2)
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].set_xlabel("Steps")
    axes[0, 0].grid(alpha=0.3)
    
    axes[0, 1].plot(steps, history["entropy"], color='#FF9800', linewidth=1.2)
    axes[0, 1].set_title("Routing Entropy")
    axes[0, 1].set_xlabel("Steps")
    axes[0, 1].grid(alpha=0.3)
    
    axes[0, 2].plot(steps, history["num_leaves"], color='#4CAF50', linewidth=1.2)
    axes[0, 2].set_title("Tree Size (Leaves)")
    axes[0, 2].set_xlabel("Steps")
    axes[0, 2].grid(alpha=0.3)
    
    axes[1, 0].plot(steps, history["accuracy"], color='#9C27B0', linewidth=1.2)
    axes[1, 0].set_title("Accuracy")
    axes[1, 0].set_xlabel("Steps")
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].grid(alpha=0.3)
    
    if history.get("total_params"):
        params_m = [p / 1e6 for p in history["total_params"]]
        axes[1, 1].plot(steps, params_m, color='#F44336', linewidth=1.2)
        axes[1, 1].set_title("Trainable Params (M)")
        axes[1, 1].set_xlabel("Steps")
        axes[1, 1].grid(alpha=0.3)
    else:
        axes[1, 1].set_visible(False)

    # Loss smoothed (rolling average)
    if len(history["loss"]) > 10:
        kernel = 10
        smoothed = np.convolve(history["loss"], np.ones(kernel)/kernel, mode='valid')
        axes[1, 2].plot(steps[:len(smoothed)], smoothed, color='#00BCD4', linewidth=1.2)
        axes[1, 2].set_title(f"Smoothed Loss (avg {kernel})")
        axes[1, 2].set_xlabel("Steps")
        axes[1, 2].grid(alpha=0.3)
    else:
        axes[1, 2].set_visible(False)

    fig.suptitle("Project Tree — Training Dashboard", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_metrics.png"), dpi=300)
    plt.close()

# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(TRAIN_CFG["save_dir"])
    save_dir.mkdir(exist_ok=True)
    
    # Init W&B
    wandb.init(project=TRAIN_CFG["project_name"], config=TRAIN_CFG)

    print("\n📦 Initializing Data & Encoders...")
    tree_data = TreeOmniDataset()
    encoder = TreeEncoder(device=device)
    
    print("🧠 Initializing Brain Stem & Decoders...")
    router = GenesisRouter(d_model=512).to(device)
    decoders = GenesisDecoders(d_model=512).to(device)
    sampler = TaskSampler(tree_data, encoder, TRAIN_CFG["batch_size"], device)

    # System & Parameter Summary
    encoder_params = sum(p.numel() for p in encoder.model.parameters())
    router_total, router_train = count_params(router)
    decoder_total, decoder_train = count_params(decoders)
    total_trainable = router_train + decoder_train

    print(f"\n{'='*60}")
    print(f"  SYSTEM SUMMARY")
    print(f"{'='*60}")
    print(f"  Device:            {device}")
    if device.type == "cuda":
        print(f"  GPU:               {torch.cuda.get_device_name(0)}")
        gpu_props = torch.cuda.get_device_properties(0)
        print(f"  GPU Memory:        {gpu_props.total_mem / 1e9:.1f} GB total")
        print(f"  VRAM Allocated:    {torch.cuda.memory_allocated() / 1e6:.1f} MB")
        print(f"  VRAM Reserved:     {torch.cuda.memory_reserved() / 1e6:.1f} MB")
    print(f"  Encoder (frozen):  {fmt_params(encoder_params)}")
    print(f"  Router:            {fmt_params(router_train)} trainable / {fmt_params(router_total)} total")
    print(f"  Decoders:          {fmt_params(decoder_train)} trainable / {fmt_params(decoder_total)} total")
    print(f"  Total Trainable:   {fmt_params(total_trainable)}")
    print(f"  Dataset:           {len(tree_data):,} samples")
    print(f"  Curriculum:        {len(TRAIN_CFG['phases'])} phases, {sum(p['steps'] for p in TRAIN_CFG['phases']):,} total steps")
    print(f"{'='*60}")

    # Optimizer
    optimizer = torch.optim.AdamW([
        {"params": router.parameters(), "lr": TRAIN_CFG["lr_router"]},
        {"params": decoders.parameters(), "lr": TRAIN_CFG["lr_decoders"]},
    ])

    total_steps = sum(p["steps"] for p in TRAIN_CFG["phases"])
    history = defaultdict(list)
    topology_timeline = []
    step_timer = time.time()
    
    print("\n🚀 Starting Project Tree Evolution\n")

    pbar = tqdm(range(1, total_steps + 1), desc="Training", unit="step",
                bar_format="{l_bar}{bar:30}{r_bar}", dynamic_ncols=True)
    
    for step in pbar:
        # 1. Determine Curriculum Phase
        cumulative = 0
        current_phase = TRAIN_CFG["phases"][-1]
        for p in TRAIN_CFG["phases"]:
            cumulative += p["steps"]
            if step <= cumulative:
                current_phase = p
                break
                
        active_tasks = current_phase["tasks"]
        batch = sampler.sample_batch(active_tasks)
        if not batch: continue

        # 2. Forward Pass (Think for `max_hops` cycles)
        optimizer.zero_grad()
        out, weights, entropy, queries = router(batch["embeddings"], max_hops=TRAIN_CFG["max_hops"])

        # 3. Compute Decoders & Loss
        total_loss = 0.0
        step_acc = []
        
        for i, (task, modality, label) in enumerate(zip(batch["tasks"], batch["modalities"], batch["labels"])):
            intent = out[i].unsqueeze(0)
            loss, mets = decoders.compute_loss(intent, {"label": [label]}, task, modality)
            total_loss += loss
            if "acc" in mets: step_acc.append(mets["acc"])

        # 4. Backward Pass
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), TRAIN_CFG["grad_clip"])
        torch.nn.utils.clip_grad_norm_(decoders.parameters(), TRAIN_CFG["grad_clip"])
        optimizer.step()

        # 5. Evolution Checks (Spawn / Upgrade / Prune)
        new_leaf = router.maybe_spawn(entropy.item(), total_loss.item(), queries, step)
        if new_leaf:
            optimizer.add_param_group({"params": new_leaf.parameters(), "lr": TRAIN_CFG["lr_leaves"]})
            
        router.maybe_upgrade(step)
        if step % 500 == 0: router.maybe_prune(step)

        # 6. Progress Bar (updates every step)
        avg_acc = np.mean(step_acc) if step_acc else 0.0
        pbar_stats = {
            "phase": current_phase["name"].split("_", 1)[-1],
            "loss": f"{total_loss.item():.3f}",
            "acc": f"{avg_acc:.2f}",
            "leaves": len(router.leaves),
        }
        if device.type == "cuda":
            pbar_stats["vram"] = f"{torch.cuda.memory_allocated()/1e6:.0f}MB"
        pbar.set_postfix(pbar_stats, refresh=False)

        # 7. Detailed Logging
        if step % TRAIN_CFG["log_every"] == 0:
            elapsed = time.time() - step_timer
            steps_per_sec = TRAIN_CFG["log_every"] / max(elapsed, 1e-6)
            step_timer = time.time()

            router_total, router_train = count_params(router)
            decoder_total, decoder_train = count_params(decoders)
            total_trainable = router_train + decoder_train

            log_dict = {
                "Train/Loss": total_loss.item(),
                "Train/Accuracy": avg_acc,
                "Train/Steps_Per_Sec": steps_per_sec,
                "Routing/Entropy": entropy.item(),
                "Routing/Total_Leaves": len(router.leaves),
                "Params/Router_Trainable": router_train,
                "Params/Decoder_Trainable": decoder_train,
                "Params/Total_Trainable": total_trainable,
                "Phase": current_phase["name"],
                "Step": step,
            }

            if device.type == "cuda":
                mem = gpu_mem_stats()
                log_dict["GPU/Allocated_MB"] = mem["allocated_mb"]
                log_dict["GPU/Reserved_MB"] = mem["reserved_mb"]
                log_dict["GPU/Peak_MB"] = mem["peak_mb"]

            wandb.log(log_dict)

            history["step"].append(step)
            history["loss"].append(total_loss.item())
            history["entropy"].append(entropy.item())
            history["num_leaves"].append(len(router.leaves))
            history["total_params"].append(total_trainable)
            history["accuracy"].append(avg_acc)

            gpu_str = f" | VRAM: {torch.cuda.memory_allocated()/1e6:.0f}MB" if device.type == "cuda" else ""
            tqdm.write(
                f"  [{step}/{total_steps}] {current_phase['name']} "
                f"| Loss: {total_loss.item():.3f} "
                f"| Acc: {avg_acc:.2f} "
                f"| Leaves: {len(router.leaves)} "
                f"| Params: {fmt_params(total_trainable)} "
                f"| {steps_per_sec:.1f} it/s"
                f"{gpu_str}"
            )

        # Save Checkpoint & Topology Map
        if step % TRAIN_CFG["save_every"] == 0:
            topo_state = capture_topology(router)
            topology_timeline.append({"step": step, "tree": topo_state})
            
            torch.save({
                "router": router.state_dict(),
                "decoders": decoders.state_dict(),
                "step": step
            }, save_dir / f"checkpoint_step_{step}.pt")

    pbar.close()

    # ─────────────────────────────────────────────
    # POST-TRAINING FINALIZATION
    # ─────────────────────────────────────────────
    print("\n🏁 Training Complete. Running Final Evaluation...")
    
    all_tasks = list(TREE_CONFIGS.keys())
    eval_results = evaluate(router, decoders, sampler, all_tasks, steps=100)
    
    print("\n📊 Final Evaluation Metrics:")
    for metric, val in eval_results.items():
        print(f"  -> {metric}: {val:.4f}")
        wandb.log({f"Eval/{metric}": val})

    # Save Final Models
    print("\n💾 Saving final models and graphs...")
    torch.save(router.state_dict(), save_dir / "genesis_router_final.pt")
    torch.save(decoders.state_dict(), save_dir / "genesis_decoders_final.pt")
    
    # Save the Animation Timeline
    with open(save_dir / "topology_timeline.json", "w") as f:
        json.dump(topology_timeline, f, indent=2)
        
    # Save Matplotlib Graphs
    save_training_graphs(history, save_dir)
    
    wandb.finish()
    print("✅ Project Tree Sequence Concluded Successfully.")

if __name__ == "__main__":
    train()