"""Поиск по локальным учебным материалам и ответы с проверяемыми источниками."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from config import LOCAL_MODEL_ENABLED, MODEL
from document_index import DocumentIndex, IndexSyncError, chunks_for_page
from llm import _read_local, ollama_model_available, validate_ollama_answer

DATA = Path(__file__).resolve().parent / "data"
ROOT = Path(os.environ.get("NAVIGATOR_MATERIALS_DIR", DATA / "materials"))
STORE = Path(os.environ.get("NAVIGATOR_E5_INDEX_DIR", DATA / ".index-e5" / "v1"))
EMPTY = "В учебных материалах недостаточно данных для ответа."

def conceptual(question):
    q = question.lower()
    if re.search(r"пререквизит|перед изучением|семестр|какие дисциплин|учебн\w* план|экзамен|зач[её]т|маршрут|порядке изучать", q):
        return False
    return bool(re.search(r"какова|какие темы|что (такое|означает|представляет)|как (работает|устроен|примен|постро)|из каких|этап|отлич|разниц|сравни|объясни|определени|расскажи|зачем|для чего|в ч[её]м|принцип|сколько .+ в (?!семестр|учебн|программ|курсе|дисциплин|плане|магистратур)", q))



@lru_cache(maxsize=4)
def _library(root, store):
    return DocumentIndex(root, store)


def library():
    return _library(str(ROOT), str(STORE))


def library_status():
    return library().status()


def sync_documents(force=False):
    return library().sync(force=force)


def store_document(name, content):
    return library().add(name, content)


def remove_document(name):
    return library().remove(name)


def source_bytes(title, sha256):
    if os.environ.get("NAVIGATOR_LOCAL")!="1":
        raise PermissionError("Исходные документы доступны только при локальном запуске.")
    return library().source_bytes(title, sha256)


class _Manifest(tuple):
    """Снимок входных файлов для совместимости с диагностическими сценариями."""
    def __new__(cls, root, rows):
        obj = super().__new__(cls, rows)
        obj.root = Path(root)
        return obj


def manifest(root=None):
    root=Path(root) if root is not None else ROOT
    idx=_library(str(root),str(STORE))
    return _Manifest(root,tuple((root/d["name"],d["sha256"],d["bytes"],d["url"]) for d in idx.snapshot()))


class _CollectionView:
    def __init__(self,index):
        self.index=index

    def count(self):
        return self.index.status()["chunk_count"]


def local_index(files=None):
    if files is None:
        idx=library()
    else:
        folder=getattr(files,"root",None) or (Path(files[0][0]).parent if files else ROOT)
        # Диагностический вызов для другой папки не переключает основной индекс.
        import hashlib
        store=(STORE if folder.resolve()==ROOT.resolve() else
               STORE.parent / ("diagnostic-"+hashlib.sha256(str(folder.resolve()).encode()).hexdigest()[:16]))
        idx=_library(str(folder),str(store))
    s=idx.sync()
    return (_CollectionView(idx) if s["chunk_count"] else None,idx.encoder,s["warnings"])


def build(client,files):
    """Старый клиент не используется: пространство E5 всегда отдельное."""
    return local_index(files)


_LABELS={
    "лекци": r"лекци[а-яё]*", "глав": r"глав[а-яё]*", "раздел": r"раздел[а-яё]*",
    "тем": r"тем(?:а|ы|е|у|ой|ам|ах|ами)?", "практик": r"практик[а-яё]*"
}
_REFERENCE=re.compile(r"(?<!\w)("+("|".join(_LABELS.values()))+
                      r")\s*(?:(?:№|номер[а-яё]*)\s*)?(\d+(?:\.\d+)*)(?![.\d]\d)",re.I)


def requested_section(question):
    m=_REFERENCE.search(question)
    if not m:
        if re.search(r"\bцел[ьяеию][а-яё]*\b",question,re.I) and re.search(r"осво[а-яё]*|изуч[а-яё]*|дисциплин[а-яё]*|курс[а-яё]*",question,re.I):
            def objective(text):
                match=re.search(r"\bцелью\s+(?:освоения|изучения)|\bцель\s+(?:изучения|освоения)\s+(?:дисциплины|курса)|\bцель\s+(?:курса|дисциплины)\s*[:–—-]",text,re.I)
                if not match:
                    return ""
                end=re.search(r"(?<=[.!?])\s+|\s+\d+\.\d+\s+",text[match.end():])
                return text[match.start():match.end()+end.start() if end else len(text)].strip()
            return objective
        # В вопросе «где описаны X и Y» нужна выдержка с обоими терминами, а не только один из них.
        pair=re.search(r"(?:описан[а-яё]*|рассмотрен[а-яё]*|упомянут[а-яё]*|сравни(?:те)?)\s+([^?;]{2,90}?)\s+и\s+([^?;]{2,90})",question,re.I)
        if pair:
            groups=[]
            for piece in pair.groups():
                words=[w for w in re.findall(r"[а-яёa-z]{3,}",piece.casefold().replace("ё","е")) if w not in {"как","для","или","это"}]
                if not words or len(words)>5:return None
                groups.append([w if w.isascii() else w[:(3 if len(w)<=4 else 5)] for w in words])
            def together(text):
                spans=[]
                labels=list(_REFERENCE.finditer(text))
                for i,label in enumerate(labels):
                    end=labels[i+1].start() if i+1<len(labels) else len(text)
                    part=text[label.start():end]
                    part=re.split(r"/(?:лек|пр|лаб|ср|пз)/",part,maxsplit=1,flags=re.I)[0].strip()
                    spans.append(part)
                if not spans:
                    sentences=list(re.finditer(r"[^.!?;]+(?:[.!?;]|$)",text))
                    for i,item in enumerate(sentences):
                        spans.extend(text[item.start():other.end()].strip() for other in sentences[i:i+2])
                for part in sorted(spans,key=len):
                    normal=part.casefold().replace("ё","е")
                    if all(all(re.search(r"\b"+re.escape(w),normal) for w in group) for group in groups):
                        return part
                return ""
            return together
        return None
    kind=next(k for k in _LABELS if m[1].casefold().startswith(k))
    target=tuple(int(n) for n in m[2].split("."))
    def scope(text):
        for row in _REFERENCE.finditer(text):
            value=tuple(int(n) for n in row[2].split("."))
            if not row[1].casefold().startswith(kind) or value!=target: continue
            end=len(text)
            following=_REFERENCE.search(text,row.end())
            if following: end=following.start()
            for boundary in re.finditer(r"/(?:лек|пр|лаб|ср|пз)/",text[row.end():end],re.I):
                end=row.end()+boundary.start()
                break
            return text[row.start():end].strip()
        return ""
    return scope


def _search(idx,q):
    section=requested_section(q)
    return idx.query(q,limit=12,text_filter=section) if section else idx.query(q,limit=8)


def _relevant(q,hits):
    stop=set("""что это как для чем чём при или его она они том кто где чего есть про
        какое какой какой-то какова какое какие каких какими состоит этапов основных работает работы
        функция работа расскажи объясни почему сколько означает сравните также можно либо между
        предмет предмете системе такую нужны зачем этого основные темы включает тему метод такое нужен
        этот такие такой программы программе программ дисциплины дисциплине ниту мисис""".replace("ё","е").split())
    q=q.lower().replace("ё","е")
    terms=set(re.findall(r"[а-я]{3,}|[a-z]{2,}|\d+",q))-stop
    if not terms:
        return []
    def stem(t):
        return t[:(3 if len(t)<5 else 5)] if not t.isascii() else t
    words={stem(t) for t in terms}
    exact={t for t in terms if t.isascii()}
    scored=[]
    section=requested_section(q)
    for h in hits:
        excerpt=section(h["text"]) if section else h["text"]
        if not excerpt: continue
        if section: h=dict(h,focus=excerpt)
        tokens=set(re.findall(r"[а-я]+|[a-z]+|\d+",excerpt.lower().replace("ё","е")))
        matched={t for t in words if any((u.startswith(t) if not t.isascii() else t==u) for u in tokens)}
        coverage=len(matched)/len(words)
        if exact and not exact<=tokens:
            continue
        if not matched or coverage<0.44:
            continue
        # Денежный ответ требует денежного факта, а не только названия учреждения или продукта.
        if re.search(r"стоимост|рубл|цен[ауые]|лицензи",q) and not re.search(r"(?:\d[\d\s,.]*\s*(?:₽|руб|доллар|евро))|бесплат|безвозмезд",h["text"],re.I):
            continue
        if h["score"]>=.60:
            scored.append((h["score"]+.10*coverage,h))
    result=[];seen=set()
    for _,h in sorted(scored,key=lambda s:s[0],reverse=True):
        if h["doc"] not in seen:
            seen.add(h["doc"]); result.append(dict(h,id=str(len(result)+1)))
        if len(result)==3:break
    return result


def retrieve(index, question):
    return _relevant(question,_search(index[0].index,question)) if index[0] else []


def grounded_sentences(answer, passage):
    """Показываются только непрерывные выдержки из найденной страницы."""
    normal=lambda t: " ".join(t.split()).casefold().strip().rstrip(".!?;")
    boundaries=r"(?<=[.!?;])\s+|\s*[•➢]\s*"
    source={normal(sentence.strip().strip("«»“”\"")) for sentence in re.split(boundaries,passage)}
    selected=[]
    for sentence in re.split(boundaries,answer):
        candidate=sentence.strip().strip("«»“”\"")
        if len(candidate)>=15 and normal(candidate) in source:
            selected.append(candidate)
    return " ".join(selected)


def _generate(question, hits, trace=None):
    if not hits:
        return EMPTY, []
    if not ollama_model_available(MODEL, timeout=1.5):
        raise ValueError(f"В Ollama недоступна модель {MODEL}.")
    terms={w[:5] for w in re.findall(r"[а-яё]{4,}|[a-z]{2,}",question.lower())}
    options=[]
    for h in hits[:3]:
        excerpt=h.get("focus") or h["text"]
        sentences=([excerpt] if h.get("focus") and len(excerpt)<=520 else
                   [v.strip().strip("«»“”\"") for v in re.split(r"(?<=[.!?;])\s+|\s*[•➢]\s*",excerpt)])
        sentences=[v for v in sentences if len(v)>=15 and not re.search(r"https?://|\[[^\]]+\]",v)]
        if sentences:
            sentence=max(sentences,key=lambda v:sum(t in v.casefold() for t in terms))
            if not any(row[1]==sentence for row in options):
                options.append((h,sentence))
    if not options: return EMPTY,[]
    context="\n".join(f"{n}: {v[:165]}" for n,(_,v) in enumerate(options,1))
    body=dict(model=MODEL, stream=False, keep_alive="5m",
        options=dict(seed=42,num_ctx=640,num_predict=14,temperature=0,num_thread=2),
        system="Выбери номер цитаты, которая отвечает на вопрос. Если ни одна не подходит, ответь 0.",
        prompt=question[:250]+"\n"+context+"\nНомер:",
        format=dict(type="object",properties=dict(n=dict(type="integer",enum=list(range(len(options)+1)))),
                    required=["n"],additionalProperties=False))
    response=_read_local("/api/generate",timeout=75,body=json.dumps(body).encode())
    try:
        obj=json.loads(response["response"])
        if response.get("done_reason")=="length" or not isinstance(obj,dict) or set(obj)!={"n"}:
            raise ValueError
        n=obj["n"]
        if type(n) is not int or not 0<=n<=len(options):
            raise ValueError
        if trace is not None:
            trace.append(dict(selected=n,offered=len(options)))
        if not n:
            return EMPTY,[]
        h,sentence=options[n-1]
        span=h.get("focus")
        answer=(sentence if span and sentence==span and span in h["text"] else
                grounded_sentences(sentence,span or h["text"]))
        if not answer:
            return EMPTY,[]
        checked=validate_ollama_answer(json.dumps({"answer":answer+" ["+h["id"]+"]","sources":[h["id"]]}),
                                      {row["id"] for row in hits})
        return checked,[h]
    except (ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Не удалось проверить ответ и ссылку модели.") from None



def _quote(h,question):
    # Берётся буквальная подстрока из найденной страницы.
    text=(h.get("focus") or h["text"]).strip()
    if len(text)<=350:
        return text
    candidates=[s for s in re.split(r"(?<=[.!?;])\s+",text) if len(s)>20]
    terms={w[:5] for w in re.findall(r"[а-яё]{4,}|[a-z]{2,}",question.lower())}
    sentence=max(candidates,key=lambda s:sum(t in s.lower() for t in terms),default=text)
    return sentence[:350].rstrip()+("…" if len(sentence)>350 else "")


def _extractive(q,hits):
    return "\n\n".join(f"«{_quote(h,q)}» [{h['id']}]" for h in hits[:3])


def _answer(q,hits,trace=None):
    if not hits: return EMPTY, [], "empty"
    if requested_section(q) and len({h["title"] for h in hits})>1:
        return "Такой номер есть в нескольких документах. Уточните источник.\n\n"+_extractive(q,hits),hits,"extractive"
    if LOCAL_MODEL_ENABLED:
        try:
            # Модель выбирает основание; сам текст и страницу нельзя заменить свободной генерацией.
            text,refs=_generate(q,hits,trace)
            if refs: return text,refs,"qwen"
        except (OSError,ValueError,TypeError,KeyError,TimeoutError):
            pass
    return _extractive(q,hits), hits, "extractive"


def generate(question,hits,trace=None):
    answer,refs,_=_answer(question,hits,trace)
    return answer,refs


def answer_materials(question):
    q=" ".join(str(question).split())[:1000]
    if not q:
        return dict(answer="Введите вопрос по учебным материалам.",sources=[],mode="empty",status="Пустой запрос.")
    try:
        index=library()
        hits=_relevant(q,_search(index,q))
        answer,sources,mode=_answer(q,hits)
        status={"empty":"Подтверждённый фрагмент не найден.","qwen":"Локальная Qwen выбрала цитату; текст и страница взяты из документа.",
                "extractive":"Дословные выдержки из материалов, без пересказа моделью."}[mode]
        return dict(answer=answer,sources=sources,mode=mode,status=status)
    except (IndexSyncError,ValueError,OSError,RuntimeError,ImportError) as exc:
        return dict(answer="Поиск по материалам пока недоступен. Учебный план и граф работают отдельно.",
                    sources=[],mode="unavailable",status=str(exc))
