"""Executed exclusively in the project venv by main.py."""
import argparse
import gc
import json
import logging
from pathlib import Path
from collections import Counter
from utils import log, save, read, read_rows, sha
from config import TRANSLATION_MODEL, EMBED_MODEL
from language import build_chunks, apply_reviews, finish
from search import entries, answer
from evaluation import evaluate

def imports():
    import numpy as np
    import scipy, sklearn, torch, transformers, sentence_transformers
    from sklearn.metrics import roc_curve
    from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
    from sentence_transformers import SentenceTransformer
    import sentencepiece,langdetect
    versions={x.__name__:getattr(x,"__version__","installed") for x in [np,scipy,sklearn,torch,transformers,sentence_transformers,sentencepiece,langdetect]}
    print("Verified imports:",versions,flush=True)
    device="cuda" if torch.cuda.is_available() else "cpu"
    print("Device:",device,torch.cuda.get_device_name(0) if device=="cuda" else "",flush=True)
    return np,torch,M2M100ForConditionalGeneration,M2M100Tokenizer,SentenceTransformer,langdetect,device,versions

def translations(root,chunks,torch,Model,Tokenizer,device):
    # Cache each translated chunk independently for resume.
    cache=root/"translations";cache.mkdir(exist_ok=True)
    model=tokenizer=None
    queued=[c for c in chunks if c["translation_status"]=="not_translated"]
    log.info("Translation candidates %d. Yiddish/uncertain passages use published or human-reviewed translation.",len(queued))
    for i,c in enumerate(queued,1):
        key=sha(json.dumps([TRANSLATION_MODEL,c["language"],c["content_hash"],"v1"],sort_keys=True))
        path=cache/(key+".json")
        if path.exists():
            entry=read(path)
            if entry.get("key")==key and entry.get("hebrew_translation"):
                c.update(hebrew_translation=entry["hebrew_translation"],translation_status="machine_translation")
                log.info("Translation %d/%d | CACHE %s",i,len(queued),c["chunk_id"])
                continue
        if tokenizer is None:
            log.info("Loading translation model %s",TRANSLATION_MODEL)
            tokenizer=Tokenizer.from_pretrained(TRANSLATION_MODEL)
        lang=c["language"]
        if lang not in tokenizer.lang_code_to_id:
            c["translation_status"]="unsupported_language";continue
        if model is None:
            log.info("Loading translation weights on %s",device)
            model=Model.from_pretrained(TRANSLATION_MODEL).to(device).eval()
        tokenizer.src_lang=lang
        def pieces(s):
            if len(tokenizer.encode(s,add_special_tokens=True))<=240:return [s]
            mid=len(s)//2
            cut=s.rfind(" ",max(1,mid-80),mid+1)
            if cut<=0:cut=mid
            if cut<=0:raise ValueError("Cannot split oversized translation input")
            return pieces(s[:cut])+pieces(s[cut:])
        outputs=[]
        for part in pieces(c["original"]):
            encoded=tokenizer(part,return_tensors="pt",truncation=False).to(device)
            with torch.inference_mode():
                ids=model.generate(**encoded,forced_bos_token_id=tokenizer.get_lang_id("he"),num_beams=3,max_new_tokens=512)
            output=tokenizer.decode(ids[0],skip_special_tokens=True).strip()
            if not output or tokenizer.eos_token_id not in ids[0][1:].tolist() or not any("א"<=x<="ת" for x in output):
                outputs=[];break
            outputs.append(output)
        if outputs:
            he=" ".join(outputs)
            save(path,dict(key=key,hebrew_translation=he))
            c.update(hebrew_translation=he,translation_status="machine_translation")
        else:c["translation_status"]="review_required"
        log.info("Translation %d/%d | %s → he | %s | %s",i,len(queued),lang,c["chunk_id"],c["translation_status"])
    del model,tokenizer
    gc.collect()
    if device=="cuda":torch.cuda.empty_cache()

def fingerprint(index):
    return sha(json.dumps([EMBED_MODEL,index],ensure_ascii=False,sort_keys=True))

def build(root,docs,np,torch,Model,Tokenizer,Encoder,langdetect,device):
    langdetect.DetectorFactory.seed=0
    def detector(s):
        result=langdetect.detect_langs(s)[0]
        return result.lang,result.prob
    chunks=build_chunks(docs,root,detector)
    apply_reviews(root,chunks)
    translations(root,chunks,torch,Model,Tokenizer,device)
    finish(root,chunks)
    index=entries(chunks)
    if not index:raise RuntimeError("No passages for indexing")
    key=fingerprint(index)
    folder=root/"embeddings"/key
    folder.mkdir(parents=True,exist_ok=True)
    log.info("Loading %s on %s",EMBED_MODEL,device)
    encoder=Encoder(EMBED_MODEL,device=device)
    encoder.max_seq_length=1024
    dim=encoder.get_sentence_embedding_dimension()
    shards=[]
    for start in range(0,len(index),256):
        end=min(start+256,len(index));path=folder/f"{start:08d}.npy"
        if path.exists():
            a=np.load(path,allow_pickle=False)
            if a.shape!=(end-start,dim) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=.02):
                raise ValueError(f"Invalid vector cache: {path.name}")
            log.info("Embedding %d/%d | CACHE",end,len(index))
        else:
            a=encoder.encode([e["text"] for e in index[start:end]],batch_size=4 if device=="cuda" else 2,
                             normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype("float32")
            if a.shape!=(end-start,dim) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=.02):raise ValueError("Invalid model vectors")
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as f:np.save(f,a,allow_pickle=False)
            temp.replace(path)
            log.info("Embedding %d/%d | SAVED",end,len(index))
        shards.append(a)
    save(root/"active_index.json",dict(key=key,model=EMBED_MODEL,rows=len(index),dimension=dim))
    log.info("Semantic index ready: %d rows x %d dimensions",len(index),dim)
    return chunks,index,encoder,np.concatenate(shards,axis=0)

def load(root,np,Encoder,device):
    chunks=read_rows(root/"chunks.jsonl");index=entries(chunks);meta=read(root/"active_index.json")
    if fingerprint(index)!=meta["key"]:raise RuntimeError("Data/index mismatch. Re-run --stage build --ml.")
    arrays=[]
    for start in range(0,len(index),256):
        a=np.load(root/"embeddings"/meta["key"]/f"{start:08d}.npy",allow_pickle=False)
        if a.shape!=(min(256,len(index)-start),meta["dimension"]) or not np.isfinite(a).all() or not np.allclose(np.linalg.norm(a,axis=1),1,atol=.02):
            raise ValueError("Invalid vector shard")
        arrays.append(a)
    encoder=Encoder(EMBED_MODEL,device=device);encoder.max_seq_length=1024
    return chunks,index,encoder,np.concatenate(arrays,axis=0)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("action",choices=["preflight","build","ask"])
    p.add_argument("--question",default="חכמת התכונה");p.add_argument("--show-full",action="store_true")
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(levelname)s | %(message)s")
    np,torch,Model,Tokenizer,Encoder,langdetect,device,versions=imports()
    save(args.root/"ml_environment.json",dict(device=device,versions=versions))
    if args.action=="preflight":return
    docs=read_rows(args.root/"originals.jsonl")
    if args.action=="build":chunks,index,encoder,vectors=build(args.root,docs,np,torch,Model,Tokenizer,Encoder,langdetect,device)
    else:chunks,index,encoder,vectors=load(args.root,np,Encoder,device)
    q=encoder.encode([args.question],normalize_embeddings=True,convert_to_numpy=True)[0]
    answer(args.root,args.question,docs,chunks,index,dense=vectors@q,full=args.show_full)
    if args.action=="build":
        evaluate(args.root,docs,chunks,index,lambda question:vectors@encoder.encode([question],normalize_embeddings=True,convert_to_numpy=True)[0])

if __name__=="__main__":main()
