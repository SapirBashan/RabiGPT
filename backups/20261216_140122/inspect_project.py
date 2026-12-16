#!/usr/bin/env python3
"""Phase 0: Environment inspection and source backup script."""

import os
import sys
import json
import shutil
import logging
import subprocess
from datetime import datetime
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("inspect_project")

def backup_code():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = Path("backups") / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)
    
    # Backup root python scripts and config
    for ext in ("*.py", "*.json", "*.txt", "*.md"):
        for f in Path(".").glob(ext):
            shutil.copy2(f, backup_dir)
            
    # Backup src
    if Path("src").exists():
        shutil.copytree("src", backup_dir / "src")
        
    # Backup tests
    if Path("tests").exists():
        shutil.copytree("tests", backup_dir / "tests")
        
    log.info(f"Source code and configs backed up to: {backup_dir}")
    return str(backup_dir)

def check_ml_environment():
    venv_python = Path(".venv-ml-312/bin/python")
    if not venv_python.exists():
        log.warning("Isolated ML environment (.venv-ml-312) not found!")
        return {"status": "missing"}
        
    script = """
import sys
import json
try:
    import torch
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    total_mem = torch.cuda.get_device_properties(0).total_memory if cuda_avail else 0
    
    import transformers
    import sentence_transformers
    import numpy as np
    import scipy
    import sklearn
    import sentencepiece
    import langdetect
    
    versions = {
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "sentencepiece": getattr(sentencepiece, "__version__", "installed"),
        "langdetect": "installed"
    }
    print(json.dumps({
        "cuda_available": cuda_avail,
        "device_name": device_name,
        "gpu_vram_gb": round(total_mem / (1024**3), 2) if cuda_avail else 0,
        "packages": versions
    }))
except Exception as e:
    print(json.dumps({"error": str(e)}))
"""
    try:
        proc = subprocess.run([str(venv_python), "-c", script], capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)
    except Exception as e:
        log.error(f"Failed to check ML environment: {e}")
        return {"error": str(e)}

def inspect_dataset():
    data_dir = Path("data/full")
    stats = {}
    if not data_dir.exists():
        log.warning("data/full directory does not exist.")
        return stats
        
    # Originals
    orig_path = data_dir / "originals.jsonl"
    if orig_path.exists():
        with open(orig_path, "r", encoding="utf-8") as f:
            letters = [json.loads(line) for line in f]
            stats["original_letters_count"] = len(letters)
            stats["distinct_letter_ids"] = len(set(d.get("id") for d in letters))
            
    # Chunks
    chunks_path = data_dir / "chunks.jsonl"
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
            stats["total_passages"] = len(chunks)
            
            # Languages and translation statuses
            lang_counts = {}
            trans_counts = {}
            for c in chunks:
                l = c.get("language", "unknown")
                t = c.get("translation_status", "unknown")
                lang_counts[l] = lang_counts.get(l, 0) + 1
                trans_counts[t] = trans_counts.get(t, 0) + 1
            stats["language_distribution"] = lang_counts
            stats["translation_status_distribution"] = trans_counts
            
    # Active index / embeddings metadata
    index_path = data_dir / "active_index.json"
    if index_path.exists():
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
                stats["active_index"] = idx
        except Exception as e:
            stats["active_index_error"] = str(e)
            
    return stats

def inspect_model_cache():
    cache_path = Path("model_cache")
    if not cache_path.exists():
        return []
    models = []
    hub_path = cache_path / "hub"
    if hub_path.exists():
        for item in hub_path.iterdir():
            if item.is_dir() and item.name.startswith("models--"):
                models.append(item.name.replace("models--", "").replace("--", "/"))
    return models

def main():
    log.info("Starting Phase 0 Environment Inspection & Backup...")
    Path("reports").mkdir(exist_ok=True)
    
    # 1. Backup
    backup_path = backup_code()
    
    # 2. System info
    disk = shutil.disk_usage("/")
    sys_info = {
        "python_version": sys.version,
        "working_directory": str(Path.cwd().resolve()),
        "disk_space_gb": {
            "total": round(disk.total / (1024**3), 2),
            "used": round(disk.used / (1024**3), 2),
            "free": round(disk.free / (1024**3), 2)
        }
    }
    
    # 3. ML Environment
    ml_info = check_ml_environment()
    
    # 4. Data inspection
    data_info = inspect_dataset()
    
    # 5. Model cache
    models_cached = inspect_model_cache()
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "backup_directory": backup_path,
        "system_info": sys_info,
        "ml_environment": ml_info,
        "dataset_inspection": data_info,
        "cached_models": models_cached
    }
    
    report_file = Path("reports/environment_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        
    log.info(f"System: Python {sys.version.split()[0]}, Free Disk: {sys_info['disk_space_gb']['free']} GB")
    if "cuda_available" in ml_info:
        log.info(f"GPU: {ml_info['device_name']} (CUDA: {ml_info['cuda_available']}, VRAM: {ml_info['gpu_vram_gb']} GB)")
    if "original_letters_count" in data_info:
        log.info(f"Dataset: {data_info['original_letters_count']} letters, {data_info.get('total_passages', 0)} passages")
        if "active_index" in data_info:
            log.info(f"Active Index: {data_info['active_index'].get('rows')} rows, {data_info['active_index'].get('dimension')} dims ({data_info['active_index'].get('model')})")
    log.info(f"Inspection report written to: {report_file}")

if __name__ == "__main__":
    main()
