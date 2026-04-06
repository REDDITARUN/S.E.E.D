import logging
import torch
from torch.utils.data import Dataset, DataLoader
import datasets
from datasets import load_dataset
from typing import Dict, List, Any
import warnings

warnings.filterwarnings("ignore")

# --- RESEARCH CONFIGURATION ---
PROJECT_NAME = "Tree"
MAX_SAMPLES = 50000  
SEED = 42

# Configure professional logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] (Project %(name)s) %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(PROJECT_NAME)

# --- SILENCE THIRD-PARTY NOISE ---
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("filelock").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)
datasets.logging.set_verbosity_error()

# --- TREE TASK REGISTRY (THE COGNITIVE DOMAINS) ---
TREE_CONFIGS = {
    # 1. GENERAL VISION -> LOGITS
    "cifar100": {"path": "cifar100", "split": "train", "modality": "vision_cls"},
    "tiny_imagenet": {"path": "zh-plus/tiny-imagenet", "split": "train", "modality": "vision_cls"},
    
    # 2. SCIENTIFIC/MEDICAL VISION -> LOGITS
    "beans": {"path": "beans", "split": "train", "modality": "vision_cls"},
    
    # 3. GENERAL TEXT -> LOGITS
    "ag_news": {"path": "ag_news", "split": "train", "modality": "text_cls"},
    "sst2": {"path": "glue", "subset": "sst2", "split": "train", "modality": "text_cls"},
    
    # 4. TEXT COMPARISON -> SCALAR
    "stsb": {"path": "glue", "subset": "stsb", "split": "train", "modality": "text_reg"},
    
    # 5. LANGUAGE MODELING -> SEQUENCE
    "shakespeare": {"path": "tiny_shakespeare", "split": "train", "modality": "text_seq"},
    
    # 6. MATH & LOGIC -> SEQUENCE
    "gsm8k": {"path": "gsm8k", "subset": "main", "split": "train", "modality": "text_seq"},
    
    # 7. CODING & PROGRAMMING -> SEQUENCE
    "mbpp": {"path": "mbpp", "split": "train", "modality": "text_seq"},
    
    # 8. CROSS-MODAL MATCHING -> SCALAR
    "flickr30k": {"path": "lmms-lab/flickr30k", "split": "test", "modality": "vision_text_match"}, 
    
    # 9. CROSS-MODAL REASONING (VQA) -> SEQUENCE
    "aokvqa": {"path": "HuggingFaceM4/A-OKVQA", "split": "train", "modality": "vision_seq"},
}

def fetch_and_cap(task_name: str, config: Dict[str, str]) -> List[Dict[str, Any]]:
    """Downloads datasets to local cache, strictly shuffles, and cuts off at MAX_SAMPLES."""
    logger.info(f"Fetching [ {task_name.upper()} ] to local cache...")
    try:
        ds = load_dataset(
            config["path"], 
            name=config.get("subset"), 
            split=config["split"], 
            trust_remote_code=True
        )
        
        full_len = len(ds)
        if full_len > MAX_SAMPLES:
            ds = ds.shuffle(seed=SEED).select(range(MAX_SAMPLES))
            logger.info(f"  -> Capped: {full_len:,} down to {MAX_SAMPLES:,} samples.")
        else:
            logger.info(f"  -> Full dataset loaded: {full_len:,} samples.")
            
        return [item for item in ds]
        
    except Exception as e:
        logger.error(f"  -> FAILED to load {task_name}: {e}")
        return []

# --- THE UNIFIED OMNI DATASET ---
class TreeOmniDataset(Dataset):
    def __init__(self):
        super().__init__()
        self.samples: List[Dict[str, Any]] = []
        self.task_registry: List[str] = list(TREE_CONFIGS.keys())
        
        logger.info("Initializing Heterogeneous Data Streams...")
        
        for task_name, config in TREE_CONFIGS.items():
            raw_data = fetch_and_cap(task_name, config)
            if not raw_data: continue
                
            task_id = self.task_registry.index(task_name)
            modality = config["modality"]
            
            for item in raw_data:
                parsed_item = {
                    "task_name": task_name,
                    "task_id": task_id,
                    "modality": modality,
                }
                
                try:
                    # Vision Classification (CIFAR, Tiny-ImageNet, Beans)
                    if modality == "vision_cls":
                        parsed_item["input_img"] = item.get("image") or item.get("img")
                        parsed_item["label"] = item.get("label") or item.get("labels") or item.get("fine_label")
                        
                    # Text Classification (AG News, SST2)
                    elif modality == "text_cls":
                        parsed_item["input_text"] = item.get("text") or item.get("sentence")
                        parsed_item["label"] = item.get("label")
                        
                    # Text Regression (STS-B)
                    elif modality == "text_reg":
                        parsed_item["input_text_1"] = item.get("sentence1")
                        parsed_item["input_text_2"] = item.get("sentence2")
                        parsed_item["label"] = item.get("label")
                        
                    # Text Sequence (Shakespeare, Math, Code)
                    elif modality == "text_seq":
                        if task_name == "gsm8k":
                            parsed_item["input_text"] = f"Math Problem: {item.get('question')}"
                            parsed_item["target_text"] = item.get("answer")
                        elif task_name == "mbpp":
                            parsed_item["input_text"] = f"Write Python code for: {item.get('text')}"
                            parsed_item["target_text"] = item.get("code")
                        else:
                            text = item.get("text", "").strip()
                            if len(text) < 10: continue 
                            parsed_item["input_text"] = text
                            parsed_item["target_text"] = text # For auto-regressive self-prediction
                        
                    # Vision-Text Match (Flickr30k)
                    elif modality == "vision_text_match":
                        parsed_item["input_img"] = item.get("image")
                        parsed_item["input_text"] = item.get("caption") or (item.get("sentences")[0] if "sentences" in item else "")
                        parsed_item["label"] = 1.0 
                        
                    # Vision Sequence / VQA (A-OKVQA)
                    elif modality == "vision_seq":
                        parsed_item["input_img"] = item.get("image")
                        # Combine question and target answer
                        if task_name == "aokvqa":
                            parsed_item["input_text"] = f"Question: {item.get('question')}"
                            # A-OKVQA has 'direct_answers', we grab the first one
                            ans = item.get("direct_answers", [""])[0]
                            parsed_item["target_text"] = ans
                        else:
                            parsed_item["target_text"] = item.get("caption") or item.get("text")
                        
                    if any(k in parsed_item for k in ["input_img", "input_text", "input_text_1"]):
                        self.samples.append(parsed_item)
                        
                except Exception:
                    continue 

        logger.info(f"✅ Tree Omni-Dataset Compilation Complete! Total Valid Samples: {len(self.samples):,}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]

def tree_collate_fn(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return batch

# --- SANITY CHECK EXECUTION ---
if __name__ == "__main__":
    logger.info("Running Data Engine Sanity Check...")
    tree_data = TreeOmniDataset()
    dataloader = DataLoader(tree_data, batch_size=32, shuffle=True, collate_fn=tree_collate_fn)
    
    sample_batch = next(iter(dataloader))
    
    logger.info("--- BATCH INSPECTION ---")
    logger.info(f"Batch Size: {len(sample_batch)}")
    
    modalities_in_batch = {}
    for s in sample_batch:
        mod = s['modality']
        modalities_in_batch[mod] = modalities_in_batch.get(mod, 0) + 1
        
    for mod, count in modalities_in_batch.items():
        logger.info(f" -> Modality [{mod}]: {count} items")
        
    logger.info("System Ready. Proceed to model.py for Multimodal Embedding.")