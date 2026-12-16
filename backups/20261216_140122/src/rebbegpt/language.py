"""Lossless passage boundaries and conservative language/translation handling."""
import csv
import re
from collections import Counter
from config import CHUNK_CHARS, TRANSLATION_MODEL
from utils import log, sha, read, save, save_rows

YI_MARKERS=set("איז וואס וואָס נישט ניט אויף זאל זאלן און דעם דער וואנעט ווייל אבער אויך אזוי האט האטם האבן האבען קען קענען מוז דארף מענטשן אנדערע העלפן לערנען געדולד גוטן ווילן".split())
YI_CHARS=re.compile(r"[װױײ]")
CODES={"iw":"he","heb":"he","yid":"yi","eng":"en","fra":"fr","fre":"fr","rus":"ru"}

def detect(text, source_hint="", detector=None):
    hint=(source_hint or "").lower().split("-")[0]
    hint=CODES.get(hint,hint)
    letters=[x for x in text if x.isalpha()]
    if not letters:return "und","no_letters"
    heb=sum("א"<=x<="ת" or x in "װױײ" for x in letters)/len(letters)
    words=set(re.findall(r"[א-תװױײ]+",text))
    if heb>.5 and (len(words&YI_MARKERS)>=2 or YI_CHARS.search(text) or hint=="yi"):
        return "yi","yiddish_signal"
    if detector:
        try:
            code,p=detector(text)
            code=CODES.get(code,code)
            if p>=.80 and ((code=="he" and heb>.7) or (code!="he" and heb<.25)):
                return code,"detected"
        except Exception:
            pass
    if heb>.85 and hint=="he":return "he","source_hint_and_script"
    if heb<.15 and hint and hint not in {"he","yi","und"}:return hint,"source_hint"
    return "und","needs_review"

def split_exact(text,start,end):
    while start<end:
        stop=min(start+CHUNK_CHARS,end)
        if stop<end:
            cut=max(text.rfind(" ",start+CHUNK_CHARS//2,stop),text.rfind("\n",start+CHUNK_CHARS//2,stop))
            if cut>start:stop=cut+1
        yield start,stop,text[start:stop]
        start=stop

def build_chunks(docs,root,detector=None):
    overrides=read(root/"language_overrides.json") if (root/"language_overrides.json").exists() else {}
    chunks=[]
    for i,d in enumerate(docs,1):
        text=d["text"]
        units=[]
        for m in re.finditer(r".+?(?:\n\n+|\Z)",text,re.S):
            for a,b,part in split_exact(text,m.start(),m.end()):
                lang,why=detect(part,d.get("source_language"),detector)
                if units and units[-1][2]==lang and b-units[-1][0]<=CHUNK_CHARS:
                    units[-1]=(units[-1][0],b,lang,why)
                else:units.append((a,b,lang,why))
        for a,b,lang,why in units:
            original=text[a:b]
            if not original.strip():continue
            ident=f"{d['id']}:{a}:{b}"
            override=overrides.get(ident)
            if isinstance(override,dict) and override.get("content_hash")==sha(original) and override.get("language"):
                lang,why=override["language"],"manual"
            he=original if lang=="he" else None
            status="original_hebrew" if he else ("yiddish_review_required" if lang=="yi" else "review_required" if lang=="und" else "not_translated")
            if d.get("published_hebrew_translation") and len(units)==1 and lang!="he":
                he=d["published_hebrew_translation"];status="published_translation"
            chunks.append(dict(chunk_id=ident,letter_id=d["id"],start=a,end=b,original=original,
                               source_hash=d["content_hash"],content_hash=sha(original),language=lang,
                               language_status=why,hebrew_translation=he,translation_status=status))
        if i<=5 or i%100==0 or i==len(docs):log.info("Chunking letter %d/%d | %d passages",i,len(docs),len(chunks))
    log.info("Passage languages: %s",dict(Counter(c["language"] for c in chunks)))
    return chunks

def apply_reviews(root,chunks):
    path=root/"review.csv"
    if not path.exists():return
    with path.open(encoding="utf-8-sig",newline="") as f:
        reviewed={(r["chunk_id"],r["content_hash"]):r for r in csv.DictReader(f)
                  if r.get("reviewed_hebrew","").strip() and r.get("reviewer","").strip()}
    count=0
    for c in chunks:
        r=reviewed.get((c["chunk_id"],c["content_hash"]))
        if r and c["language"]!="he":
            c.update(hebrew_translation=r["reviewed_hebrew"].strip(),translation_status="human_reviewed_translation",
                     reviewer=r["reviewer"].strip())
            count+=1
    log.info("Human-reviewed passages applied: %d",count)

def export_review(root,chunks):
    path=root/"review.csv"
    old=[]
    if path.exists():
        with path.open(encoding="utf-8-sig",newline="") as f:old=list(csv.DictReader(f))
    by={(r["chunk_id"],r["content_hash"]):r for r in old}
    for c in chunks:
        if c["language"]=="he":continue
        k=(c["chunk_id"],c["content_hash"])
        row=by.get(k,{})
        by[k]=dict(chunk_id=c["chunk_id"],content_hash=c["content_hash"],language=c["language"],
                   original=c["original"],candidate_hebrew=c.get("hebrew_translation") or "",
                   status=c["translation_status"],reviewed_hebrew=row.get("reviewed_hebrew",""),reviewer=row.get("reviewer",""))
    fields=["chunk_id","content_hash","language","original","candidate_hebrew","status","reviewed_hebrew","reviewer"]
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(by.values())
    temp.replace(path)
    log.info("Review CSV: %d current or saved review rows",len(by))

def finish(root,chunks):
    apply_reviews(root,chunks)
    export_review(root,chunks)
    save_rows(root/"chunks.jsonl",chunks)
    log.info("Translation statuses: %s",dict(Counter(c["translation_status"] for c in chunks)))
