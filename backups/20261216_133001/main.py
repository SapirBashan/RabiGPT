#!/usr/bin/env python3
"""Run from a terminal. All default operations use the standard library."""
import argparse
import sys
import time
import traceback
from pathlib import Path

# Add core package to path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "rebbegpt"))

from config import HOME, DATA, VERSION
from utils import setup_log, log, read_rows, save, now
from download import download
from language import build_chunks, finish
from search import answer, entries, show_letter
from checks import write_report
from evaluation import evaluate
from environment import prepare, run

def main():
    p=argparse.ArgumentParser(description="RebbeGPT | API letters, translation and retrieval")
    p.add_argument("--mode",choices=["pilot","full"],default="pilot")
    p.add_argument("--stage",choices=["all","download","build","ask","show","doctor","test","audit"],default="all")
    p.add_argument("--ml",action="store_true",help="Use isolated ML environment for neural translation/semantic indexing")
    p.add_argument("--question",default="חכמת התכונה")
    p.add_argument("--show-full",action="store_true",help="Display the complete retrieved letters")
    p.add_argument("--volume",default="1");p.add_argument("--letter",default="1")
    args=p.parse_args()
    root=DATA/args.mode;root.mkdir(parents=True,exist_ok=True)
    log_path=HOME/"logs"/f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}_{args.stage}.log"
    setup_log(log_path)
    report_path=HOME/"RebbeGPT_report.json"
    if args.stage=="test":
        from tests.test_project import run_tests
        return run_tests(root,args.mode,report_path)
    if args.stage=="audit":
        from retrieval_audit import run_audit
        mode=args.mode
        if mode=="pilot" and not (DATA/"pilot"/"active_index.json").exists() and (DATA/"full"/"active_index.json").exists():
            log.info("Pilot mode has no active ML index; auditing 'full' dataset.")
            mode="full"
        return run_audit(mode)
    state=dict(mode=args.mode,stage=args.stage,ml=args.ml,status="running",started=now())
    t=time.monotonic()
    log.info("="*65)
    log.info("RebbeGPT %s | %s | stage %s | backend %s",VERSION,args.mode,args.stage,"ML" if args.ml else "keyword")
    log.info("Python %s | %s",sys.version.split()[0],sys.executable)
    log.info("Data folder %s | Log %s",root,log_path)
    log.info("="*65)
    def step(name):
        state["current_step"]=name;save(root/"run_state.json",state)
        log.info("========== %s ==========",name)
    try:
        if args.stage=="doctor":
            # No mutation of data or prior status; optional ML import check.
            if args.ml:
                py=prepare();run([py,HOME/"src"/"rebbegpt"/"ml_worker.py",root,"preflight"])
            log.info("Basic Python imports OK")
            write_report(root,args.mode,report_path);return 0
        if args.stage in ("all","download"):
            step("1. API catalog and text acquisition");docs=download(root,args.mode)
        elif args.stage in ("build","ask","show"):
            docs=read_rows(root/"originals.jsonl")
            if not docs:raise RuntimeError("No original letters. Run --stage download first.")
        if args.stage in ("all","build","ask"):
            if args.ml:
                step("2. Isolated ML environment and import validation")
                py=prepare()
                step("3. ML build and query" if args.stage!="ask" else "3. ML query")
                cmd=[py,HOME/"src"/"rebbegpt"/"ml_worker.py",root,"ask" if args.stage=="ask" else "build","--question",args.question]
                if args.show_full:cmd.append("--show-full")
                run(cmd)
            else:
                if args.stage in ("all","build"):
                    step("2. Language detection, chunking and review (keyword mode)")
                    chunks=build_chunks(docs,root)
                    finish(root,chunks)
                    (root/"active_index.json").unlink(missing_ok=True) # old ML index is no longer active
                    log.info("Keyword build completed; neural translation requires --ml")
                else:chunks=read_rows(root/"chunks.jsonl")
                step("3. BM25 search")
                answer(root,args.question,docs,chunks,entries(chunks),full=args.show_full)
                if args.stage in ("all","build"):evaluate(root,docs,chunks,entries(chunks))
        if args.stage=="show":
            step("Show source letter")
            matches=[d for d in docs if d["volume"]==args.volume and d["letter"]==args.letter]
            if not matches:raise ValueError("Letter unavailable in the selected data folder")
            chunks=read_rows(root/"chunks.jsonl") if (root/"chunks.jsonl").exists() else []
            for doc in matches:show_letter(doc,chunks)
        state.update(status="complete",elapsed_seconds=round(time.monotonic()-t,2),ended=now())
        log.info("COMPLETED in %.1f seconds",time.monotonic()-t)
        code=0
    except (Exception,KeyboardInterrupt) as exc:
        state.update(status="failed",error=type(exc).__name__,http=getattr(exc,"code",None),exit_code=getattr(exc,"returncode",None),ended=now())
        log.error("FAILED during %s: %s",state.get("current_step","setup"),exc)
        log.error("%s",traceback.format_exc())
        code=1
    if args.stage!="doctor":save(root/"run_state.json",state)
    write_report(root,args.mode,report_path)
    log.info("Send RebbeGPT_report.json if you need help. Full logs remain in logs/.")
    return code

if __name__=="__main__":sys.exit(main())
