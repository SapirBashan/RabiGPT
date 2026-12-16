"""Catalog, resumable API acquisition and original HTML parsing."""
import json
import re
import time
from html.parser import HTMLParser
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from config import API, WORK_ID, PILOT_LETTERS, PAGE_SIZE, REQUEST_DELAY, REQUEST_TIMEOUT
from utils import log, sha, save, read, atomic_write, save_rows, now

def get(url, params=None):
    if params: url += "?" + urlencode(params)
    for attempt in range(1, 4):
        try:
            req = Request(url, headers={"User-Agent": "RebbeGPT-AcademicResearch/5.0", "Accept": "*/*"})
            with urlopen(req, timeout=REQUEST_TIMEOUT) as response:
                data = response.read()
                log.info("HTTP %s | %s bytes | %s", response.status, len(data), url.split("?")[0])
            time.sleep(REQUEST_DELAY)
            return data
        except HTTPError as exc:
            log.warning("HTTP %s (attempt %s/3)", exc.code, attempt)
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            header = exc.headers.get("Retry-After", "")
            try: delay = float(header)
            except ValueError: delay = 60 if exc.code == 429 else 2**attempt
            if delay > 120:
                log.warning("Server requests a long pause. Stop and resume later.")
                raise
            time.sleep(max(REQUEST_DELAY, delay))
        except (URLError, TimeoutError):
            if attempt == 3: raise
            log.warning("Connection failed. Retry %s/3", attempt+1)
            time.sleep(2**attempt)

def metadata(item):
    d = item["data"]
    if d.get("work") != WORK_ID or item.get("type") != "unit":
        raise ValueError("Unexpected catalog entity")
    if not re.fullmatch(r"rh-[a-zA-Z0-9_-]+", item["id"]):
        raise ValueError("Invalid letter ID")
    pos = {p["level"]: str(p["value"]) for p in d.get("position", [])}
    src = d.get("bodySource") or {}
    label = d.get("label") or {}
    return dict(id=item["id"], work_id=WORK_ID, volume=pos.get("volume"), letter=pos.get("letter"),
                printed_page=pos.get("page"), title=label.get("he") if isinstance(label, dict) else str(label),
                source_id=src.get("sourceId"), text_url=src.get("copy"), credit=src.get("credit"),
                licence=src.get("licence"), rights=src.get("rights"), revision=item.get("rev"),
                path=item.get("path"), edition_languages=[e.get("language") for e in d.get("editions",[]) if e.get("language")])

def selected(items, mode):
    if mode == "full": return items
    return [i for i in items if metadata(i)["volume"]=="1" and metadata(i)["letter"] in PILOT_LETTERS]

def catalog(root, mode, fetch=get):
    final=root/"catalog.json"
    partial=root/"catalog_checkpoint.json"
    if final.exists():
        state=read(final)
        log.info("Cached catalog: %d inspected entities; API total %s",len(state["items"]),state["total"])
        if state.get("mode")!=mode: raise ValueError("Catalog mode mismatch")
        if mode=="full" and (not state["complete"] or len(state["items"])!=state["total"]): raise ValueError("Invalid full catalog cache")
        for item in state["items"]:metadata(item)
        return state
    state=read(partial) if partial.exists() else dict(items=[],cursor=None,total=None,page=0,complete=False,seen=[],mode=mode)
    if state.get("mode")!=mode: raise ValueError("Checkpoint mode mismatch")
    by={i["id"]:i for i in state["items"]}
    while not state["complete"] and (mode=="full" or not PILOT_LETTERS.issubset({metadata(i)["letter"] for i in selected(list(by.values()),mode)})):
        params=dict(field="work",type="unit",limit=PAGE_SIZE)
        if state["cursor"]:params["cursor"]=state["cursor"]
        page=json.loads(fetch(f"{API}/entities/{WORK_ID}/linked",params))
        if state["total"] is not None and page["total"]!=state["total"]:
            raise RuntimeError("Catalog changed during traversal. Preserve checkpoint and start a fresh catalog snapshot.")
        for item in page["items"]:
            metadata(item)
            if item["id"] in by:raise RuntimeError("Repeated catalog entity; pagination is not advancing")
            by[item["id"]]=item
        nxt=page.get("next")
        if nxt and (nxt in state["seen"] or not page["items"]):raise RuntimeError("Invalid repeated or empty catalog page")
        seen=state["seen"]+([nxt] if nxt else [])
        state.update(items=list(by.values()),cursor=nxt,total=page["total"],page=state["page"]+1,complete=not bool(nxt),seen=seen)
        save(partial,state)
        log.info("Catalog page %d | %d / %d | selected %d",state["page"],len(by),state["total"],len(selected(list(by.values()),mode)))
    if state["complete"] and len(by)!=state["total"]:raise RuntimeError("Catalog count mismatch")
    if not selected(state["items"],mode):raise RuntimeError("No selected source records")
    save(final,state)
    partial.unlink(missing_ok=True)
    return state

class ArticleParser(HTMLParser):
    """Keep body, editorial aside and source footer in separate buffers."""
    VOID={"br","img","hr","meta","link","input","wbr","source","area","base","embed","col","param","track"}
    BLOCK={"p","div","li","h1","h2","h3","blockquote","section"}
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack=[]
        self.buffers={"body":[],"notes":[],"citation":[]}
        self.article=None
        self.articles=0
    def target(self):
        if any(t=="script" or t=="style" for t,_ in self.stack):return None
        return next((kind for _,kind in reversed(self.stack) if kind),None)
    def append(self,text):
        target=self.target()
        if target:self.buffers[target].append(text)
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        kind=None
        if tag=="article":
            self.articles+=1
            self.article=attrs
            kind="body"
        elif self.target():
            if tag=="aside":kind="notes"
            if tag=="footer":kind="citation"
            if tag=="script" or tag=="style":kind=None
        if tag in ("br","hr"):self.append("\n")
        if tag not in self.VOID:self.stack.append((tag,kind))
    def handle_startendtag(self,tag,attrs):
        self.handle_starttag(tag,attrs)
        if tag not in self.VOID:self.handle_endtag(tag)
    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:
                if tag in self.BLOCK:self.append("\n\n")
                del self.stack[i:]
                return
    def handle_data(self,data):self.append(data)
    def value(self,kind):
        text="".join(self.buffers[kind])
        return re.sub(r"\n\s*\n(?:\s*\n)*","\n\n",text).strip()

def parse_letter(raw,item):
    meta=metadata(item)
    p=ArticleParser()
    p.feed(raw.decode("utf-8-sig"))
    p.close()
    if p.articles!=1 or not p.value("body"):raise ValueError("Expected exactly one nonempty article")
    if meta["source_id"] and p.article.get("data-id")!=meta["source_id"]:raise ValueError("Article identity does not match catalog")
    body=p.value("body")
    published=None
    marker=re.search(r"(?m)^\s*[\[(]?תרגום\s+(?:חו?פשי|לעברית|המערכת)\s*[\])]?:?\s*$",body)
    if marker and body[:marker.start()].strip() and body[marker.end():].strip():
        published=body[marker.end():].strip()
        body=body[:marker.start()].strip()
    citation=p.value("citation")
    if not meta["printed_page"]:
        match=re.search(r"עמ['׳]?\s*([א-ת0-9\-]+)",citation)
        if match:meta["printed_page"]=match.group(1)
    return dict(**meta,text=body,published_hebrew_translation=published,notes=p.value("notes"),citation=citation,
                source_language=p.article.get("lang"),content_hash=sha(body),html_hash=sha(raw),
                fetched_at=now(),synthetic=False,origin="chassidushub-api")

def download(root,mode,fetch=get):
    state=catalog(root,mode,fetch)
    items=selected(state["items"],mode)
    linked=[i for i in items if metadata(i)["text_url"]]
    missing=[metadata(i) for i in items if not metadata(i)["text_url"]]
    save(root/"missing_links.json",missing)
    log.info("Selected %d letters | text links %d | missing %d",len(items),len(linked),len(missing))
    docs=[];errors=[];cached=0
    for n,item in enumerate(linked,1):
        m=metadata(item); ident=m["id"]
        raw_path=root/"html"/(ident+".html")
        record_path=root/"letters"/(ident+".json")
        try:
            u=urlparse(m["text_url"])
            if u.scheme!="https" or u.netloc!="api.chassidushub.org" or not u.path.startswith("/v1/texts/"):
                raise ValueError("Unexpected API text URL")
            if raw_path.exists() and record_path.exists():
                old=read(record_path)
                if old.get("text_url")==m["text_url"] and old.get("html_hash")==sha(raw_path.read_bytes()) and old.get("content_hash")==sha(old["text"]) and old.get("id")==ident:
                    doc=parse_letter(raw_path.read_bytes(),item)
                    cached+=1
                    log.info("[%d/%d] CACHE volume %s letter %s %s",n,len(linked),m["volume"],m["letter"],ident)
                else: raise ValueError("Cache integrity or API URL changed; inspect the cached files")
            else:
                raw=fetch(m["text_url"])
                doc=parse_letter(raw,item)
                atomic_write(raw_path,raw)
                log.info("[%d/%d] DOWNLOADED volume %s letter %s | %s chars | %s",n,len(linked),m["volume"],m["letter"],len(doc["text"]),ident)
            save(record_path,doc)
            docs.append(doc)
        except Exception as exc:
            error=dict(id=ident,type=type(exc).__name__,http=getattr(exc,"code",None))
            errors.append(error)
            log.error("[%d/%d] FAILED %s | %s",n,len(linked),ident,exc)
            if isinstance(exc,HTTPError) and exc.code in (401,403,429):break
    save_rows(root/"originals.jsonl",docs)
    report=dict(api_total=state["total"],catalog_complete=state["complete"],catalog_inspected=len(state["items"]),
                selected=len(items),linked=len(linked),missing_links=len(missing),loaded=len(docs),cached=cached,errors=errors,
                acquisition_complete=len(docs)==len(linked) and bool(linked) and (mode=="full" or len(linked)==len(PILOT_LETTERS)))
    save(root/"download_summary.json",report)
    log.info("Download summary: %d / %d linked letters, %d cached, %d errors",len(docs),len(linked),cached,len(errors))
    if not docs:raise RuntimeError("No API letter bodies available. No fallback data added.")
    if not report["acquisition_complete"]:raise RuntimeError("Acquisition incomplete. Cached letters saved; rerun download to resume.")
    return docs
