"""Independent, no-network checks. Fixtures never enter real corpus folders."""
import io
import json
import tempfile
import unittest
import sys
from pathlib import Path

# Add core package to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rebbegpt"))

from config import API,WORK_ID,PILOT_LETTERS,HOME
from download import parse_letter,download,catalog
from language import build_chunks,finish,detect,apply_reviews
from search import entries,search
from checks import inspect
from utils import sha,read,save,log,now

def item(n):
    return dict(id=f"rh-test-{n}",type="unit",rev=1,data=dict(work=WORK_ID,position=[dict(level="volume",value="1"),dict(level="letter",value=str(n))],
                bodySource=dict(sourceId=f"test:{n}",copy=f"{API}/texts/test-{n}",credit="TEST FIXTURE")))
def html(n):
    return (f'<article lang="he" data-id="test:{n}"><p>חכמת התכונה<br>בעניין לימוד {n}</p><aside class="notes"><p>הערת עורך</p></aside><footer class="source">עמ׳ א</footer></article>').encode()

class PipelineTests(unittest.TestCase):
    def test_parser(self):
        d=parse_letter(html(1),item(1))
        self.assertIn("חכמת התכונה",d["text"])
        self.assertNotIn("הערת עורך",d["text"])
        self.assertEqual(d["notes"],"הערת עורך")
        self.assertEqual(d["printed_page"],"א")
        self.assertEqual(d["content_hash"],sha(d["text"]))
        with self.assertRaises(ValueError):parse_letter(html(2),item(1))
    def test_published_translation(self):
        d=parse_letter('<article data-id="test:1" lang="fr"><p>Bonjour</p><p>תרגום חפשי</p><p>שלום</p></article>'.encode(),item(1))
        self.assertEqual(d["text"],"Bonjour")
        self.assertEqual(d["published_hebrew_translation"],"שלום")
    def test_language(self):
        self.assertEqual(detect("עס איז וויכטיק און מען דארף","he")[0],"yi")
        self.assertEqual(detect("השלום והברכה","he")[0],"he")
        self.assertEqual(detect("Bonjour",None)[0],"und")
    def test_pagination_resume_search(self):
        calls=[]
        fixtures=[item(n) for n in sorted(map(int,PILOT_LETTERS))]
        def fetch(url,params=None):
            calls.append((url,params))
            if params is not None:
                if "cursor" in params:return json.dumps(dict(items=fixtures[2:],total=5,next=None)).encode()
                return json.dumps(dict(items=fixtures[:2],total=5,next="test-next")).encode()
            return html(int(url.rsplit("-",1)[1]))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            docs=download(root,"pilot",fetch)
            self.assertEqual(len(docs),5)
            self.assertTrue(any(p and p.get("cursor")=="test-next" for _,p in calls))
            calls.clear()
            docs=download(root,"pilot",fetch)
            self.assertEqual(calls,[])
            chunks=build_chunks(docs,root);finish(root,chunks)
            self.assertTrue(search("חכמת התכונה",docs,chunks,entries(chunks)))
            self.assertFalse(search("xyzzy-unrelated",docs,chunks,entries(chunks)))
            diagnostics=inspect(root,"pilot")
            self.assertEqual(diagnostics["checks"]["chunk_integrity"],"PASS")
            docs[0]["text"]="tampered"
            with self.assertRaises(ValueError):search("חכמת התכונה",docs,chunks,entries(chunks),top_k=5)
    def test_duplicate_page_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            def fetch(url,params):
                return json.dumps(dict(items=[item(1)],total=2,next="same")).encode()
            with self.assertRaises(RuntimeError):catalog(Path(tmp),"full",fetch)
    def test_yiddish_review_and_hash(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d=parse_letter('<article data-id="test:1" lang="yi"><p>עס איז וויכטיק און מען דארף לערנען</p></article>'.encode(),item(1))
            chunks=build_chunks([d],root);finish(root,chunks)
            self.assertEqual(chunks[0]["translation_status"],"yiddish_review_required")
            self.assertIsNone(chunks[0]["hebrew_translation"])
            path=root/"review.csv"
            with path.open(encoding="utf-8-sig",newline="") as f:
                rows=list(csv.DictReader(f))
            rows[0]["reviewed_hebrew"]="תרגום בדיקה";rows[0]["reviewer"]="test reviewer"
            with path.open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            apply_reviews(root,chunks)
            self.assertEqual(chunks[0]["translation_status"],"human_reviewed_translation")
            chunks[0]["content_hash"]="changed"
            chunks[0]["hebrew_translation"]=None
            apply_reviews(root,chunks)
            self.assertIsNone(chunks[0]["hebrew_translation"])
    def test_full_checkpoint(self):
        records=[item(1),item(2)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=[]
            def fail(url,params):
                calls.append(params)
                if params.get("cursor"):raise TimeoutError("test fault")
                return json.dumps(dict(items=records[:1],total=2,next="next")).encode()
            with self.assertRaises(TimeoutError):catalog(root,"full",fail)
            def resume(url,params):
                self.assertEqual(params.get("cursor"),"next")
                return json.dumps(dict(items=records[1:],total=2,next=None)).encode()
            self.assertEqual(len(catalog(root,"full",resume)["items"]),2)

def run_tests(root,mode,out):
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PipelineTests))
    print(stream.getvalue())
    report=inspect(root,mode)
    report["software_tests"]=dict(ran=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful())
    report["summary"]="NEEDS ATTENTION" if not result.wasSuccessful() or "FAIL" in report["checks"].values() else ("TESTS PASSED; NO LIVE DATA" if not report.get("letters") else "TESTS PASSED; SEE DATA CHECKS")
    save(out,report)
    print("Report saved:",out)
    return 0 if result.wasSuccessful() and "FAIL" not in report["checks"].values() else 1

if __name__=="__main__":
    import argparse,sys
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=["pilot","full"],default="pilot");a=p.parse_args()
    root=HOME/"data"/a.mode;root.mkdir(parents=True,exist_ok=True)
    sys.exit(run_tests(root,a.mode,HOME/"RebbeGPT_report.json"))
