"""
Project Tree — Unified Omni-Encoder
====================================
A single, frozen CLIP model that maps ALL modalities into a strict 512-dimensional latent space.
For cross-modal inputs (Image + Text), it fuses them via superposition (addition + normalization)
so the Router only ever sees a 512d vector.

Usage:
    encoder = TreeEncoder(device="cuda")
    out = encoder.encode_vision(images)
    out = encoder.encode_text(texts)
    out = encoder.encode_cross(images, texts)
"""

import torch
import torch.nn.functional as F
import open_clip

class TreeEncoder:
    """
    Frozen CLIP encoder.
    Every single method returns a strict 512-dimensional vector:
        {"cls": (B, 512), "modality": str}
    """

    def __init__(self, device="cuda", model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model = self.model.to(device).eval()
        self.d_model = 512

        # Freeze everything. The Sensory Cortex does not learn; the Tree does.
        for p in self.model.parameters():
            p.requires_grad = False

        print(f"🌲 TreeEncoder ready | {model_name} | Latent Space: {self.d_model}D | device={device}")

    @torch.no_grad()
    def encode_vision(self, images):
        """Images → 512d."""
        emb = self.model.encode_image(images.to(self.device))
        emb = F.normalize(emb, dim=-1)
        return {"cls": emb, "modality": "vision"}

    @torch.no_grad()
    def encode_text(self, texts):
        """Strings → 512d."""
        tokens = self.tokenizer(texts).to(self.device)
        emb = self.model.encode_text(tokens)
        emb = F.normalize(emb, dim=-1)
        return {"cls": emb, "modality": "text"}

    @torch.no_grad()
    def encode_cross(self, images, texts):
        """
        Image + Text → 512d (Superposition Fusion).
        Fuses the two concepts into a single point in the latent space.
        """
        img_emb = self.model.encode_image(images.to(self.device))
        img_emb = F.normalize(img_emb, dim=-1)

        tokens = self.tokenizer(texts).to(self.device)
        txt_emb = self.model.encode_text(tokens)
        txt_emb = F.normalize(txt_emb, dim=-1)

        # FUSION: Add and re-normalize back to the unit sphere
        fused_emb = F.normalize(img_emb + txt_emb, dim=-1)
        
        return {"cls": fused_emb, "modality": "vision_text"}

    @torch.no_grad()
    def encode_similarity(self, texts_a, texts_b):
        """
        Text A + Text B → 512d (Superposition Fusion).
        For STS-B, paraphrase detection.
        """
        tok_a = self.tokenizer(texts_a).to(self.device)
        tok_b = self.tokenizer(texts_b).to(self.device)
        
        emb_a = F.normalize(self.model.encode_text(tok_a), dim=-1)
        emb_b = F.normalize(self.model.encode_text(tok_b), dim=-1)
        
        # FUSION: Add and re-normalize
        fused_emb = F.normalize(emb_a + emb_b, dim=-1)
        
        return {"cls": fused_emb, "modality": "text_pair"}

    def encode_batch(self, batch, modality):
        """Routes a batch to the right encoder based on modality string."""
        if modality == "vision_cls":
            return self.encode_vision(batch["input_img"])

        elif modality == "text_cls":
            return self.encode_text(batch["input_text"])

        elif modality == "text_reg":
            return self.encode_similarity(batch["input_text_1"], batch["input_text_2"])

        elif modality == "text_seq":
            texts = [batch["input_text"]] if isinstance(batch["input_text"], str) else batch["input_text"]
            return self.encode_text(texts)

        elif modality == "vision_text_match":
            return self.encode_cross(batch["input_img"], batch["input_text"])

        elif modality == "vision_seq":
            return self.encode_vision(batch["input_img"])

        else:
            raise ValueError(f"Unknown modality: {modality}")

# Quick test


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = TreeEncoder(device=device)

    B = 4
    fake_imgs = torch.randn(B, 3, 224, 224)
    fake_texts = ["hello world", "a photo of a cat", "breaking news", "the stock market"]

    print("-" * 40)
    out_v = enc.encode_vision(fake_imgs)
    print(f"Vision Only:      {out_v['cls'].shape}")

    out_t = enc.encode_text(fake_texts)
    print(f"Text Only:        {out_t['cls'].shape}")

    out_c = enc.encode_cross(fake_imgs, fake_texts)
    print(f"Fused Cross:      {out_c['cls'].shape}  <-- Notice it is 512, not 1024!")

    texts_a = ["the cat sat", "it is raining"] * 2
    texts_b = ["a cat sitting", "the weather is wet"] * 2
    out_s = enc.encode_similarity(texts_a, texts_b)
    print(f"Fused Similarity: {out_s['cls'].shape}  <-- 512 as well!")
    print("-" * 40)

    print("\n✅ Unified Latent Space successfully established.")