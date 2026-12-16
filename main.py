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
    p.add_argument("--stage",choices=["all","download","build","ask","show","doctor","test","audit",
                                      "inspect","baseline","build-v6","ask-v6","benchmark","language-audit",
                                      "translation-pilot","experiments","interactive","report",
                                      "discover-sources","download-sources","build-incremental","build-combined-index",
                                      "ask-v7","interactive-v7","evaluate-v7","report-v7"],default="all")
    p.add_argument("--ml",action="store_true",help="Use isolated ML environment for neural translation/semantic indexing")
    p.add_argument("--source",default="all",help="Target collection source (all, all-new, igrot_kodesh, toras_menachem, etc.)")
    p.add_argument("--acquisition-mode",choices=["pilot","full"],default=None,help="Explicit acquisition mode: pilot (limited) or full (unlimited)")
    p.add_argument("--limit-per-source",type=int,default=None,help="Document limit per source for downloads (applied in pilot mode)")
    p.add_argument("--question",default="חכמת התכונה")
    p.add_argument("--top-k",type=int,default=3,help="Number of accepted results to retrieve")
    p.add_argument("--show-full",action="store_true",help="Display the complete retrieved letters")
    p.add_argument("--volume",default="1");p.add_argument("--letter",default="1")
    args=p.parse_args()
    root=DATA/args.mode;root.mkdir(parents=True,exist_ok=True)

    # Automatic ML environment dispatch for ML/V6/V7 stages
    v6_ml_stages = {"baseline", "build-v6", "ask-v6", "benchmark", "translation-pilot", "experiments", "interactive"}
    v7_ml_stages = {"build-incremental", "build-combined-index", "ask-v7", "interactive-v7", "evaluate-v7"}
    all_ml_stages = v6_ml_stages | v7_ml_stages
    if (args.ml or args.stage in all_ml_stages) and not sys.executable.endswith(".venv-ml-312/bin/python"):
        import subprocess
        from environment import child_env
        py = HOME / ".venv-ml-312" / "bin" / "python"
        if py.exists():
            cmd = [str(py), "-u", str(Path(__file__).resolve())] + sys.argv[1:]
            return subprocess.call(cmd, cwd=HOME, env=child_env())

    log_path=HOME/"logs"/f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}_{args.stage}.log"
    setup_log(log_path)
    report_path=HOME/"RebbeGPT_report.json"
    if args.stage=="test":
        from tests.test_project import run_tests
        return run_tests(root,args.mode,report_path)
    if args.stage=="inspect":
        import inspect_project
        inspect_project.main()
        return 0
    if args.stage=="baseline":
        import baseline_v5
        baseline_v5.evaluate_baseline(mode=args.mode)
        return 0
    if args.stage=="language-audit":
        import language_audit
        language_audit.run_language_audit(mode=args.mode)
        return 0
    if args.stage=="translation-pilot":
        import translation_v6
        translation_v6.build_translation_pilot_benchmark()
        return 0
    if args.stage=="benchmark":
        import benchmark
        benchmark.build_blind_review_pool(mode=args.mode)
        return 0
    if args.stage=="experiments":
        import experiments
        experiments.run_comparative_experiments(mode=args.mode)
        return 0
    if args.stage=="report":
        import generate_final_package
        generate_final_package.main()
        return 0
    if args.stage=="discover-sources":
        import source_discovery
        source_discovery.run_discovery()
        return 0
    if args.stage=="download-sources":
        import download_sources
        acq_mode = args.acquisition_mode or ("pilot" if args.limit_per_source is not None else "full")
        limit = args.limit_per_source if acq_mode == "pilot" else None
        download_sources.run_multi_source_acquisition(
            mode=acq_mode,
            limit_per_source=limit,
            target_source=args.source
        )
        return 0
    if args.stage=="build-incremental":
        import incremental_embeddings
        if args.source in ("all", "all-new"):
            incremental_embeddings.build_incremental_embeddings_all()
        else:
            incremental_embeddings.generate_embeddings_for_collection(args.source)
        return 0
    if args.stage=="build-combined-index":
        from multi_source_index import MultiSourceIndex
        idx = MultiSourceIndex(base_dir=HOME)
        idx.load_collections()
        log.info("Combined multi-source index built and validated successfully.")
        return 0
    if args.stage in ("ask-v7", "interactive-v7"):
        from ml_worker import imports
        from multi_source_index import MultiSourceIndex
        from multi_source_retrieval import MultiSourceRetrieverV7
        from reranker import MultilingualRerankerV6
        from v7_pipeline import execute_v7_query
        from sentence_transformers import SentenceTransformer

        idx = MultiSourceIndex(base_dir=HOME)
        target_cols = None if args.source == "all" else [args.source]
        idx.load_collections(target_collections=target_cols)

        np_mod, torch_mod, Model, Tokenizer, Encoder, langdetect, device, versions = imports()
        encoder = SentenceTransformer("BAAI/bge-m3", device=device)
        reranker = MultilingualRerankerV6(device=device)
        retriever = MultiSourceRetrieverV7(idx, encoder=encoder, reranker=reranker)

        if args.stage == "ask-v7":
            execute_v7_query(args.question, retriever, sources=target_cols, top_k=args.top_k, show_full=args.show_full)
            return 0
        elif args.stage == "interactive-v7":
            print("\n" + "="*60)
            print("RebbeGPT V7 — Multi-Source Interactive Console")
            print("Type your question in Hebrew (or 'exit' / 'q' to quit):")
            print("="*60)
            while True:
                try:
                    q = input("\n[שאילתא רב-מקורית] > ").strip()
                    if not q or q.lower() in ("exit", "quit", "q"):
                        print("Exiting V7 console.")
                        break
                    execute_v7_query(q, retriever, sources=target_cols, top_k=args.top_k, show_full=args.show_full)
                except (KeyboardInterrupt, EOFError):
                    print("\nExiting V7 console.")
                    break
            return 0
    if args.stage=="evaluate-v7":
        import evaluate_v7
        evaluate_v7.run_v7_evaluation()
        return 0
    if args.stage=="report-v7":
        import generate_v7_package
        generate_v7_package.main()
        return 0
    if args.stage=="audit":
        from retrieval_audit import run_audit
        mode=args.mode
        if mode=="pilot" and not (DATA/"pilot"/"active_index.json").exists() and (DATA/"full"/"active_index.json").exists():
            log.info("Pilot mode has no active ML index; auditing 'full' dataset.")
            mode="full"
        return run_audit(mode)

    if args.stage in ("build-v6", "ask-v6", "interactive"):
        from ml_worker import imports, load
        from retrieval_v6 import HybridRetrieverV6
        from reranker import MultilingualRerankerV6
        from v6_pipeline import execute_v6_pipeline
        docs = read_rows(root / "originals.jsonl")
        chunks = read_rows(root / "chunks.jsonl")
        docmap = {d["id"]: d for d in docs}
        index = entries(chunks)

        np_mod, torch_mod, Model, Tokenizer, Encoder, langdetect, device, versions = imports()
        _, _, encoder, vectors = load(root, np_mod, Encoder, device)
        retriever = HybridRetrieverV6(docs, chunks, index, vectors=vectors, encoder=encoder)
        reranker = MultilingualRerankerV6(device=device)

        if args.stage == "build-v6":
            log.info("V6 Hybrid Retriever and Reranker successfully initialized and validated.")
            return 0
        elif args.stage == "ask-v6":
            execute_v6_pipeline(args.question, retriever, reranker, docmap, top_k=args.top_k, show_full=args.show_full, output_dir=root)
            return 0
        elif args.stage == "interactive":
            print("\n" + "="*60)
            print("RebbeGPT V6 — Interactive Hebrew Consultation Console")
            print("Type your question in Hebrew (or 'exit' / 'q' to quit):")
            print("="*60)
            while True:
                try:
                    q = input("\n[שאלה] > ").strip()
                    if not q or q.lower() in ("exit", "quit", "q"):
                        print("Exiting interactive console.")
                        break
                    execute_v6_pipeline(q, retriever, reranker, docmap, top_k=args.top_k, show_full=args.show_full, output_dir=root)
                except (KeyboardInterrupt, EOFError):
                    print("\nExiting interactive console.")
                    break
            return 0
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
