"""Read-only audit of the saved RebbeGPT corpus and embeddings.

Copy beside main.py and run: python3 -u retrieval_audit.py
Writes retrieval_audit.json with aggregate statistics, IDs, scores and ranks.
Does not redownload letters, regenerate embeddings, or change retrieval settings.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

# Ensure library is in path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

def rank(scores, index):
    # Scores are collapsed by letter for comparison against letter-level gold IDs.
    best={}
    for e,s in zip(index,scores):
        ident=e["chunk_id"].split(":",1)[0]
        s=float(s)
        best[ident]=max(s,best.get(ident,float("-inf")))
    return sorted(best.items(),key=lambda pair:(-pair[1],pair[0]))

def metrics(ranked,gold):
    top=ranked[:5]; ids={x[0] for x in top}
    result={"hit_count":len(top),"top5":[{"id":i,"score":round(s,6)} for i,s in top]}
    if gold:
        result.update(recall_at_5=len(ids&gold)/len(gold),
                      reciprocal_rank=next((1/i for i,(k,s) in enumerate(top,1) if k in gold),0.0))
    else:result["control_returned"]=bool(top)
    return result

def compare(query,gold,index,sparse,dense,tokens):
    sr=rank(sparse,index); dr=rank(dense,index)
    sp=[(i,s) for i,s in sr if s>0]
    dp=[(i,s) for i,s in dr if s>=.62]
    q=" ".join(tokens(query))
    exact={e["chunk_id"].split(":",1)[0] for e in index
           if len(q.split())>=2 and " "+q+" " in " "+" ".join(tokens(e["text"]))+" "}
    # Experimental comparison at letter level only; production search is passage level.
    rrf=Counter()
    for r in (sp,dp):
        for n,(ident,score) in enumerate(r,1):rrf[ident]+=1/(60+n)
    union=sorted(((i,rrf[i]) for i in set(i for i,s in sp)|set(i for i,s in dp)),key=lambda x:(-x[1],x[0]))
    guarded=sorted(((i,rrf[i]) for i in exact|set(i for i,s in dp)),key=lambda x:(-x[1],x[0]))
    result={"gold":[{"id":k,"bm25_rank":next((n for n,(i,s) in enumerate(sp,1) if i==k),None),
                     "bm25_score":next((round(s,6) for i,s in sr if i==k),None),
                     "dense_rank":next((n for n,(i,s) in enumerate(dr,1) if i==k),None),
                     "dense_score":next((round(s,6) for i,s in dr if i==k),None),
                     "exact_phrase":k in exact} for k in sorted(gold)],
            "bm25":metrics(sp,gold),
            "dense_no_threshold":metrics(dr,gold),
            "dense_thresholds":{str(t):{"candidate_letters":sum(s>=t for i,s in dr),**metrics([(i,s) for i,s in dr if s>=t],gold)}
                                for t in (.62,.55,.50,.45,.40)},
            "experimental_rrf_union":metrics(union,gold),
            "experimental_exact_or_dense":metrics(guarded,gold)}
    return result

def audit(mode):
    from config import HOME, DATA, DENSE_MIN
    from utils import read_rows,read,save,now
    from ml_worker import imports,load
    from search import bm25,search,tokens
    root=DATA/mode
    out=HOME/"retrieval_audit.json"
    report={"mode":mode,"timestamp":now(),"status":"running"}
    try:
        docs=read_rows(root/"originals.jsonl")
        lengths=[len(d["text"].strip()) for d in docs]
        print(f"Loaded {len(docs):,} saved letters",flush=True)
        report["data_quality"]={"letters":len(docs),"under_20_chars":sum(n<20 for n in lengths),
                                "under_100_chars":sum(n<100 for n in lengths),
                                "source_languages":dict(Counter(d.get("source_language") or "unknown" for d in docs))}
        np,torch,Model,Tokenizer,Encoder,langdetect,device,versions=imports()
        print("Loading existing embedding shards and cached model...",flush=True)
        chunks,index,encoder,vectors=load(root,np,Encoder,device)
        report.update(device=device,embedding_rows=len(index),dimension=vectors.shape[1],current_dense_threshold=DENSE_MIN,
                      languages=dict(Counter(c["language"] for c in chunks)),
                      yiddish_detection_reasons=dict(Counter(c.get("language_status","unknown") for c in chunks if c["language"]=="yi")),
                      translations=dict(Counter(c["translation_status"] for c in chunks)))
        questions=[{"qid":"exact-riga-phrase","question":"חכמת התכונה","relevant_ids":["rh-3qz5136p"]}]+read(HOME/"tests"/"questions.json")
        report["queries"]={}
        for row in questions:
            print("Evaluating",row["qid"],flush=True)
            q=row["question"]; gold=set(row["relevant_ids"])
            if gold and not gold.issubset({d["id"] for d in docs}):
                report["queries"][row["qid"]]={"status":"gold_not_in_corpus"};continue
            sparse=bm25(q,index)
            dense=vectors@encoder.encode([q],normalize_embeddings=True,convert_to_numpy=True)[0]
            result=compare(q,gold,index,sparse,dense,tokens)
            hits=search(q,docs,chunks,index,dense=dense)
            result["production_hybrid"]=metrics([(h["letter_id"],h["rrf"]) for h in hits],gold)
            report["queries"][row["qid"]]=result
            print("Gold diagnostics:",result["gold"],flush=True)
            print("Production hybrid:",result["production_hybrid"],flush=True)
            save(out,report)
        report["status"]="complete"
        report["warning"]="Small diagnostic set; thresholds and experimental fusion are not validated on held-out queries. Language and translation accuracy require review."
    except Exception as exc:
        report.update(status="failed",error_type=type(exc).__name__)
        raise
    finally:
        save(out,report)
        print(f"Saved {out}",flush=True)

def run_audit(mode="full"):
    from config import HOME
    from environment import child_env
    from utils import save, now
    # Use an already installed project environment rather than modifying dependencies.
    envs=[HOME/(".venv-ml-"+str(sys.version_info.major)+str(sys.version_info.minor)),
          HOME/".venv-ml-312", HOME/".venv-ml-311"]
    py=next((d/("Scripts/python.exe" if os.name=="nt" else "bin/python") for d in envs
             if (d/("Scripts/python.exe" if os.name=="nt" else "bin/python")).exists()),None)
    if py is None:
        save(HOME/"retrieval_audit.json",{"status":"failed","error_type":"ML_environment_missing","timestamp":now()})
        raise SystemExit("Existing ML environment not found. Place this next to main.py in your original project.")
    env=child_env();env["HF_HUB_OFFLINE"]="1"
    print("Using existing ML environment",py,flush=True)
    return subprocess.call([str(py),"-u",str(Path(__file__).resolve()),"--worker","--mode",mode],cwd=HOME,env=env)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["full","pilot"],default="full")
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:return audit(a.mode)
    return run_audit(a.mode)

if __name__=="__main__":
    sys.exit(main())
