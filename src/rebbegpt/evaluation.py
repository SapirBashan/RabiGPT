"""Small reproducible retrieval benchmark; extend questions.json with reviewed labels."""
from config import HOME
from search import search,entries
from utils import read,save,log

def evaluate(root,docs,chunks,index,dense_query=None):
    path=HOME/"tests"/"questions.json" if (HOME/"tests"/"questions.json").exists() else HOME/"questions.json"
    records=read(path)
    ids={d["id"] for d in docs}
    results=[]
    for row in records:
        gold=set(row["relevant_ids"])
        if gold and not gold.issubset(ids):
            results.append(dict(qid=row["qid"],status="unavailable_gold"));continue
        dense=dense_query(row["question"]) if dense_query else None
        hits=search(row["question"],docs,chunks,index,dense=dense,top_k=5)
        pred=[h["letter_id"] for h in hits]
        if gold:
            results.append(dict(qid=row["qid"],status="scored",recall_at_5=len(gold.intersection(pred))/len(gold),
                                reciprocal_rank=next((1/(i+1) for i,k in enumerate(pred) if k in gold),0.0)))
        else:
            results.append(dict(qid=row["qid"],status="control",returned=bool(pred)))
    scored=[r for r in results if r["status"]=="scored"]
    controls=[r for r in results if r["status"]=="control"]
    report=dict(backend="hybrid" if dense_query else "bm25",scored=len(scored),controls=len(controls),
                recall_at_5=sum(r["recall_at_5"] for r in scored)/len(scored) if scored else None,
                mrr_at_5=sum(r["reciprocal_rank"] for r in scored)/len(scored) if scored else None,
                control_return_rate=sum(r["returned"] for r in controls)/len(controls) if controls else None,
                results=results,warning="Tiny starter set, not a validated performance estimate.")
    save(root/"evaluation.json",report)
    log.info("Starter evaluation: %s",report)
    return report
