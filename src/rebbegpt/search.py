"""BM25 and optional hybrid retrieval. All answers are sourced excerpts."""
import math
import re
import unicodedata
from collections import Counter
from html import escape
from config import DENSE_MIN
from utils import log, save, atomic_write

def tokens(text):
    text=unicodedata.normalize("NFKD",text.casefold())
    text="".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[^\W_]+",text)

def entries(chunks):
    result=[]
    for c in chunks:
        result.append(dict(chunk_id=c["chunk_id"],variant="original",text=c["original"]))
        if c.get("hebrew_translation") and c["hebrew_translation"]!=c["original"]:
            result.append(dict(chunk_id=c["chunk_id"],variant=c["translation_status"],text=c["hebrew_translation"]))
    return result

def bm25(query,index):
    docs=[Counter(tokens(e["text"])) for e in index]
    lens=[sum(d.values()) for d in docs]
    avg=sum(lens)/max(1,len(lens)) or 1
    scores=[0.0]*len(docs)
    for word in set(tokens(query)):
        df=sum(word in d for d in docs)
        idf=math.log(1+(len(docs)-df+.5)/(df+.5))
        for i,d in enumerate(docs):
            tf=d.get(word,0)
            if tf:scores[i]+=idf*tf*2.2/(tf+1.2*(.25+.75*lens[i]/avg))
    return scores

def validate_chunks(docs,chunks):
    by={d["id"]:d for d in docs}
    if len(by)!=len(docs) or not chunks or {c["letter_id"] for c in chunks}!=set(by):
        raise ValueError("Corpus changed or chunks incomplete. Rebuild first.")
    for c in chunks:
        d=by[c["letter_id"]]
        if d["content_hash"]!=c["source_hash"] or d["text"][c["start"]:c["end"]]!=c["original"]:
            raise ValueError("Corpus and passages differ. Rebuild first.")

def search(query,docs,chunks,index,dense=None,top_k=5,dense_min=DENSE_MIN,semantic_only=False):
    if not tokens(query):raise ValueError("Empty search query")
    validate_chunks(docs,chunks)
    if dense is not None and len(dense)!=len(index):raise ValueError("Dense scores/index mismatch")
    sparse=bm25(query,index)
    mapping={c["chunk_id"]:c for c in chunks}
    docmap={d["id"]:d for d in docs}
    def distinct(scores,threshold):
        best={}
        for e,s in zip(index,scores):
            if s>=threshold:best[e["chunk_id"]]=max(float(s),best.get(e["chunk_id"],-1e9))
        return best
    sb=distinct(sparse,1e-12)
    db=distinct(dense,dense_min) if dense is not None else {}
    ranks={}
    for source in ((db,) if semantic_only else (sb,db)):
        for rank,(k,v) in enumerate(sorted(source.items(),key=lambda x:(-x[1],x[0])),1):
            ranks[k]=ranks.get(k,0)+1/(60+rank)
    # Require semantic support in hybrid mode; lexical mode requires a token match.
    allowed=db if dense is not None else sb
    matched=set();hits=[]
    for cid in sorted(allowed,key=lambda k:(-ranks[k],k)):
        c=mapping[cid];d=docmap[c["letter_id"]]
        if d["id"] in matched:continue
        if d["content_hash"]!=c["source_hash"] or d["text"][c["start"]:c["end"]]!=c["original"]:
            raise ValueError("Stored quotation does not match original letter")
        hits.append(dict(letter_id=d["id"],chunk_id=cid,volume=d["volume"],letter=d["letter"],printed_page=d["printed_page"],
                         source_url=d["text_url"],credit=d.get("credit"),citation=d.get("citation"),original=c["original"],
                         language=c["language"],hebrew_translation=c.get("hebrew_translation"),translation_status=c["translation_status"],
                         start=c["start"],end=c["end"],bm25=sb.get(cid,0),dense=db.get(cid),rrf=ranks[cid]))
        matched.add(d["id"])
        if len(hits)>=top_k:break
    return hits

def show_letter(doc,chunks):
    print("\n"+"="*65)
    print(f"כרך {doc['volume']} · אגרת {doc['letter']} · {doc.get('citation') or ''}")
    print(f"ID {doc['id']} | {doc.get('credit') or ''} | {doc.get('text_url')}")
    print("\nמקור\n"+doc["text"])
    if doc.get("published_hebrew_translation"):
        print("\nתרגום עברי שפורסם\n"+doc["published_hebrew_translation"])
    else:
        for c in chunks:
            if c["letter_id"]==doc["id"] and c["language"]!="he":
                print("\nעברית | "+c["translation_status"]+"\n"+(c.get("hebrew_translation") or "[נדרשת בדיקה]"))
    if doc.get("notes"):print("\nהערות עורכים\n"+doc["notes"])

def answer(root,query,docs,chunks,index,dense=None,full=False):
    limit=3
    hits=search(query,docs,chunks,index,dense,top_k=limit)
    accepted_count=len(hits)
    for h in hits:h["candidate_only"]=False
    if dense is not None and len(hits)<limit:
        log.info("Only %d letters passed dense threshold %.2f; checking nearest semantic candidates.",len(hits),DENSE_MIN)
        nearest=search(query,docs,chunks,index,dense,top_k=limit,dense_min=-float("inf"),semantic_only=True)
        seen={h["letter_id"] for h in hits}
        for h in nearest:
            if h["letter_id"] in seen:continue
            h["candidate_only"]=True
            hits.append(h)
            seen.add(h["letter_id"])
            if len(hits)>=limit:break
    backend="hybrid" if dense is not None else "bm25"
    log.info("Question search | backend %s | %d distinct letters",backend,len(hits))
    lines=["<meta charset='utf-8'><body dir='rtl' style='font:18px Arial;max-width:900px;margin:2em auto;white-space:pre-wrap'>",
           "<h1>"+escape(query)+"</h1>",
           "<p>תוצאות חיפוש ממקורות. יש לבדוק רלוונטיות והקשר.</p>"]
    if not accepted_count:
        message="לא נמצאו מקורות שעברו את סף החיפוש. המקורות החלשים, אם מוצגים, הם מועמדים לבדיקה בלבד."
        print(message);lines.append(escape(message))
    log.info("Returned %d letters | accepted %d | candidates %d",len(hits),accepted_count,len(hits)-accepted_count)
    for i,h in enumerate(hits,1):
        print(f"\n{i}. כרך {h['volume']} · אגרת {h['letter']} · {h['letter_id']} | {h['language']} | {h['translation_status']}")
        label="מועמד לבדיקה — מתחת לסף הדמיון" if h["candidate_only"] else ("עבר את סף הדמיון" if dense is not None else "התאמת מילות מפתח")
        score=f" | cosine={h['dense']:.4f}" if h["dense"] is not None else f" | BM25={h['bm25']:.4f}"
        print(label+score)
        print("מקור:\n"+h["original"])
        if h["translation_status"]!="original_hebrew":
            print("תרגום לעברית:\n"+(h["hebrew_translation"] or "[נדרשת בדיקה]"))
        print("מקור API:",h["source_url"])
        lines.extend(["<hr><h2>"+escape(f"{i}. כרך {h['volume']} · אגרת {h['letter']}")+"</h2>",
                      "<p>"+escape(label+score)+"</p>",escape(h["original"]),"<p>"+escape(h["translation_status"])+"</p>",
                      escape(h["hebrew_translation"] or "") if h["translation_status"]!="original_hebrew" else "",
                      "<a href='"+escape(h["source_url"],quote=True)+"'>מקור API</a>"])
        if full:show_letter(next(d for d in docs if d["id"]==h["letter_id"]),chunks)
    atomic_write(root/"last_answer.html","\n".join(lines)+"</body>")
    save(root/"last_answer.json",dict(backend=backend,question=query,hits=hits,accepted_count=accepted_count,candidate_count=len(hits)-accepted_count,abstained=not accepted_count))
    return hits
