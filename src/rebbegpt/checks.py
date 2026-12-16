"""Read-only data diagnostics for sharing; no letter bodies or queries in report."""
from collections import Counter
import platform
import shutil
from config import VERSION, PILOT_LETTERS
from utils import read, read_rows, save, sha, now, log

def inspect(root,mode):
    report=dict(version=VERSION,utc=now(),mode=mode,python=platform.python_version(),system=platform.system(),
                disk_free_gib=round(shutil.disk_usage(root).free/2**30,2),checks={})
    checks=report["checks"]
    def check(name,ok):checks[name]="SKIP" if ok is None else "PASS" if ok else "FAIL"
    section="run"
    try:
        if (root/"run_state.json").exists():
            report["run"]=read(root/"run_state.json")
            check("last_run",report["run"].get("status")=="complete")
        if (root/"download_summary.json").exists():
            report["download"]=read(root/"download_summary.json")
            check("download_complete",report["download"]["acquisition_complete"])
        else:check("download_complete",None)
        section="originals"
        if not (root/"originals.jsonl").exists():
            check("originals",None);return report
        docs=read_rows(root/"originals.jsonl");by={d["id"]:d for d in docs}
        report["letters"]=len(docs)
        check("originals",bool(docs) and len(by)==len(docs) and all(d.get("origin")=="chassidushub-api" and not d.get("synthetic") and d["text"].strip() and sha(d["text"])==d["content_hash"] for d in docs))
        check("html_integrity",all(sha((root/"html"/(d["id"]+".html")).read_bytes())==d["html_hash"] for d in docs))
        report["volumes"]=dict(Counter(d["volume"] or "unknown" for d in docs))
        section="chunks"
        if (root/"chunks.jsonl").exists():
            chunks=read_rows(root/"chunks.jsonl");ids={c["chunk_id"]:c for c in chunks}
            report["chunks"]=len(chunks);report["languages"]=dict(Counter(c["language"] for c in chunks))
            report["translation_statuses"]=dict(Counter(c["translation_status"] for c in chunks))
            check("chunk_integrity",len(ids)==len(chunks) and {c["letter_id"] for c in chunks}==set(by) and all(
                c["original"]==by[c["letter_id"]]["text"][c["start"]:c["end"]] and sha(c["original"])==c["content_hash"] and c["source_hash"]==by[c["letter_id"]]["content_hash"] for c in chunks))
            check("hebrew_original",all(c["hebrew_translation"]==c["original"] for c in chunks if c["translation_status"]=="original_hebrew"))
            check("yiddish_safe",all(c["translation_status"]!="machine_translation" for c in chunks if c["language"]=="yi"))
            if (root/"last_answer.json").exists():
                section="citations";qa=read(root/"last_answer.json");hits=qa["hits"]
                report["last_search"]=dict(backend=qa["backend"],hit_count=len(hits),abstained=qa["abstained"])
                check("citations",all(h["original"]==by[h["letter_id"]]["text"][h["start"]:h["end"]]==ids[h["chunk_id"]]["original"] and h["hebrew_translation"]==ids[h["chunk_id"]]["hebrew_translation"] for h in hits) if hits else None)
        else:check("chunks",None)
        if (root/"evaluation.json").exists():report["evaluation"]=read(root/"evaluation.json")
        if (root/"ml_environment.json").exists():report["ml"]=read(root/"ml_environment.json")
        if (root/"active_index.json").exists():
            meta=read(root/"active_index.json")
            report["embedding_index"]={k:meta[k] for k in ("model","rows","dimension")}
            section="embedding_files"
            folder=root/"embeddings"/meta["key"]
            check("embedding_files",all((folder/f"{start:08d}.npy").exists() for start in range(0,meta["rows"],256)))
            # Matrix shape and norm also checked by the ML worker at build/ask.
            if "ml" in report:report["embedding_validation"]="ML build/load validates shard dimensions, finiteness and L2 norms"
    except Exception as exc:
        check(section,False);report["diagnostic_error"]=type(exc).__name__
    return report

def write_report(root,mode,out):
    report=inspect(root,mode)
    values=report["checks"].values()
    report["summary"]="NEEDS ATTENTION" if "FAIL" in values else ("NO DATA" if not report.get("letters") else "CHECKS PASSED (see SKIP)")
    save(out,report)
    log.info("Diagnostics: %s | %s",report["summary"],out)
    return report
