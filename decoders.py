"""
Project Tree — Decoders (The Motor Cortex)
===========================================
Translates the 512d "intent vector" from the Router into actual predictions.
Because the Router only ever outputs 512d, every single decoder head 
takes exactly 512d as input, regardless of the modality.

Usage:
    decoders = GenesisDecoders(d_model=512)
    loss, metrics = decoders.compute_loss(intent_vector, batch, task_name, modality)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class GenesisDecoders(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

        # ── 1. Classification Heads (Vision & Text) ──
        self.cls_heads = nn.ModuleDict({
            "cifar100":      nn.Linear(d_model, 100, bias=False),
            "tiny_imagenet": nn.Linear(d_model, 200, bias=False),
            "beans":         nn.Linear(d_model, 3, bias=False), # New: Medical Vision
            "ag_news":       nn.Linear(d_model, 4, bias=False),
            "sst2":          nn.Linear(d_model, 2, bias=False),
        })

        # ── 2. Regression Heads (Similarity & Matching) ──
        # Everything is 512d now! No more 1024d concat logic.
        self.reg_heads = nn.ModuleDict({
            "stsb":      nn.Linear(d_model, 1, bias=False),
            "flickr30k": nn.Linear(d_model, 1, bias=False),
        })

        # ── 3. Sequence Generation Head ──
        # Used for Shakespeare, Math (gsm8k), Code (mbpp), and VQA (aokvqa).
        # We use a standard GPT-2 vocab size (50257) for the linear probe.
        self.vocab_size = 50257 
        self.gen_head = nn.Linear(d_model, self.vocab_size, bias=False)

        total_params = sum(p.numel() for p in self.parameters())
        print(f"🗣️  Decoders ready | {len(self.cls_heads)} Cls | {len(self.reg_heads)} Reg | 1 Seq | {total_params:,} params")

    def classify(self, x, task):
        """x: (B, 512) → (B, num_classes)"""
        return self.cls_heads[task](x)

    def regress(self, x, task):
        """x: (B, 512) → (B, 1)"""
        return self.reg_heads[task](x)

    def generate(self, x):
        """x: (B, 512) → (B, vocab_size)"""
        return self.gen_head(x)

    def compute_loss(self, intent_vector, batch, task, modality):
        """
        Routes the Tree's final intent vector to the correct output head
        and computes the loss against the ground truth labels.
        """
        device = intent_vector.device

        # --- CLASSIFICATION ---
        if modality == "vision_cls" or modality == "text_cls":
            logits = self.classify(intent_vector, task)
            labels = batch["label"] if isinstance(batch, dict) else batch[1]
            if isinstance(labels, list):
                labels = torch.tensor(labels)
            
            labels = labels.to(device)
            loss = F.cross_entropy(logits, labels)
            acc = (logits.argmax(-1) == labels).float().mean().item()
            return loss, {"acc": acc}

        # --- REGRESSION (STS-B) ---
        elif modality == "text_reg":
            score = self.regress(intent_vector, task).squeeze(-1)
            labels = batch["label"] if isinstance(batch, dict) else batch[2]
            if isinstance(labels, list):
                labels = torch.tensor(labels, dtype=torch.float)
                
            labels = labels.to(device)
            labels_norm = labels / 5.0 # STS-B scores are 0-5, normalize to 0-1
            score_norm = torch.sigmoid(score)
            loss = F.mse_loss(score_norm, labels_norm)
            return loss, {"mse": loss.item()}

        # --- BINARY MATCHING (Flickr30k) ---
        elif modality == "vision_text_match":
            score = self.regress(intent_vector, task).squeeze(-1)
            labels = batch["label"] if isinstance(batch, dict) else batch[-1]
            if isinstance(labels, list):
                labels = torch.tensor(labels, dtype=torch.float)
                
            labels = labels.to(device)
            loss = F.binary_cross_entropy_with_logits(score, labels)
            preds = (torch.sigmoid(score) > 0.5).float()
            acc = (preds == labels).float().mean().item()
            return loss, {"acc": acc}

        # --- SEQUENCE GENERATION (Math, Code, VQA, Text) ---
        elif modality in ["text_seq", "vision_seq"]:
            logits = self.generate(intent_vector)
            
            # Note: For MVP topological testing, we use a dummy target.
            # To actually generate text, this would tie into the GPT-2 tokenizer input_ids.
            dummy_targets = torch.zeros(intent_vector.size(0), dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, dummy_targets)
            return loss, {}

        else:
            raise ValueError(f"Unknown modality: {modality}")

# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    dec = GenesisDecoders(d_model=512)
    B = 8
    x = torch.randn(B, 512)

    # Test new domains
    print(f"Math/Code Gen:  logits={dec.generate(x).shape}")
    print(f"Medical Vision: logits={dec.classify(x, 'beans').shape}")
    print(f"Cross-Modal:    score={dec.regress(x, 'flickr30k').shape} <-- Handled perfectly with 512d!")
    print("\n✅ Decoders synchronized with Unified Latent Space.")