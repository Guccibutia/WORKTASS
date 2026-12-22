"""Локальная библиотека: неизменяемые поколения Chroma и атомарный выбор активного."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from local_privacy import configure

configure()
os.environ["OTEL_SDK_DISABLED"] = "true"

SCHEMA = "e5-pages-v1"
DIM = 384
MAX_FILE = 64 * 1024 * 1024
MAX_PAGES = 4000
BATCH = 24
_LOCKS = {}
_LOCK_GUARD = threading.Lock()


class IndexSyncError(RuntimeError):
    """Проверенное поколение сохранено; обновление не завершено."""


def _utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic(path, data):
    fd, temp = tempfile.mkstemp(prefix=".nav-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _json(path, value):
    _atomic(path, json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def _read(path):
    if path.is_symlink():
        raise ValueError("Символьная ссылка в состоянии индекса.")
    if not path.exists():
        return {}
    record=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record,dict):
        raise ValueError(f"{path.name}: ожидалась запись индекса.")
    return record


def _valid_name(name):
    if (not isinstance(name, str) or not name or len(name.encode("utf-8")) > 220
            or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name)
            or name.startswith(".") or name.rstrip(" .") != name
            or name.split(".")[0].upper() in {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))}
            or Path(name).suffix.lower() not in {".txt", ".pdf"}):
        raise ValueError("Нужно имя PDF или TXT без пути и специальных символов.")
    return name


def chunks_for_page(raw):
    raw = re.sub(r"(?<=[а-яё])-\s*\n(?=[а-яё])", "", raw, flags=re.I)
    remaining = " ".join(raw.split())
    while remaining:
        if len(remaining) <= 760:
            yield remaining
            break
        end = max((m.end() for m in re.finditer(r"[.!?;]\s+", remaining[:760]) if m.end() > 350), default=-1)
        if end < 0:
            end = remaining.rfind(" ", 350, 760)
        if end < 0:
            end = 760
        yield remaining[:end].strip()
        remaining = remaining[end:].strip()


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _url(path):
    f = path.with_suffix(".url")
    if not f.exists() or f.is_symlink() or not f.is_file() or f.stat().st_size > 2048:
        return ""
    value = f.read_text(encoding="utf-8-sig").strip()
    if not value or re.search(r"\s", value):
        return ""
    try:
        parsed = urlsplit(value)
        return value if parsed.scheme in {"http","https"} and parsed.hostname and not parsed.username and not parsed.password else ""
    except ValueError:
        return ""


def _vectors(vec, count):
    if len(vec) != count:
        raise IndexSyncError("Модель вернула другое количество векторов.")
    for v in vec:
        if len(v) != DIM or not all(math.isfinite(float(x)) for x in v) or not any(v):
            raise IndexSyncError("E5 должна вернуть конечный ненулевой вектор размерности 384.")
    return vec


class DocumentIndex:
    def __init__(self, materials, store, encoder=None):
        self.materials, self.store = Path(materials).absolute(), Path(store).absolute()
        if self.materials == self.store:
            raise ValueError("Библиотека и индекс должны находиться в разных папках.")
        if encoder is None:
            from embeddings import E5Embedder
            encoder = E5Embedder()
        self.encoder = encoder
        if encoder.dimension != DIM:
            raise ValueError("Ожидается E5 с размерностью 384.")
        self.model = str(encoder.model_id)
        self._client = None

    @property
    def active(self):
        return self.store / "active.json"

    def snapshot(self):
        if self.materials.is_symlink():
            raise ValueError("Папка материалов не должна быть символьной ссылкой.")
        if not self.materials.exists():
            return []
        rows = []
        for f in sorted(self.materials.iterdir(), key=lambda p:(p.name.casefold(),p.name)):
            if f.suffix.lower() not in {".pdf",".txt"} or f.is_symlink() or not f.is_file():
                continue
            _valid_name(f.name)
            size = f.stat().st_size
            if size > MAX_FILE:
                raise ValueError(f"{f.name}: файл больше 64 МиБ.")
            rows.append(dict(name=f.name, sha256=_file_hash(f), bytes=size, url=_url(f)))
        return rows

    @contextmanager
    def _lock(self):
        if self.store.is_symlink():
            raise ValueError("Папка индекса не должна быть символьной ссылкой.")
        self.store.mkdir(parents=True, exist_ok=True)
        with _LOCK_GUARD:
            lock = _LOCKS.setdefault(str(self.store.resolve()),threading.RLock())
        with lock:
            lf = self.store / ".write-lock"
            if lf.is_symlink():
                raise ValueError("Неправильный файл блокировки.")
            with lf.open("a+b") as f:
                if os.name == "nt":
                    import msvcrt
                    if f.seek(0, os.SEEK_END) == 0:
                        f.write(b"0"); f.flush()
                    f.seek(0)
                    until = time.monotonic() + 180
                    while True:
                        try:
                            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            if time.monotonic() > until:
                                raise IndexSyncError("Индекс занят другим процессом.")
                            time.sleep(.15)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if os.name == "nt":
                        f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _db(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings
            self._client = chromadb.PersistentClient(path=str(self.store / "chroma-e5-v1"),
                settings=Settings(anonymized_telemetry=False))
        return self._client

    def _matches(self, a, docs):
        return (a.get("schema") == SCHEMA and a.get("dimension")==DIM and a.get("model_id")==self.model
                and a.get("documents")==docs)

    def status(self):
        a,problem,docs={},{},[]
        try:
            a = _read(self.active)
            problem = _read(self.store/"last-error.json")
            docs = self.snapshot()
        except (OSError,ValueError,TypeError) as exc:
            problem={"message":"Не удалось прочитать состояние библиотеки: "+str(exc)[:300]}
        dirty = not self._matches(a,docs)
        state = ("stale" if a else "unindexed") if dirty else ("ready" if a.get("chunk_count") else "empty")
        msg = {"ready":"Индекс актуален.","empty":"Нет текстовых фрагментов.","stale":"Файлы изменились; требуется синхронизация.","unindexed":"Индекс пока не создан."}[state]
        if problem.get("message"):
            state, msg = "error", problem["message"]
        return dict(state=state, message=msg, dirty=dirty, documents=docs, document_count=len(docs),
                    unique_documents=len({d["sha256"] for d in docs}), chunk_count=a.get("chunk_count",0),
                    generation=a.get("generation"), last_sync=a.get("last_sync"), model_id=self.model, dimension=DIM,
                    warnings=a.get("warnings",[]))

    def add(self, name, data):
        name = _valid_name(name)
        if not isinstance(data,(bytes,bytearray)) or not data or len(data)>MAX_FILE:
            raise ValueError("Файл должен быть непустым и не больше 64 МиБ.")
        if name.lower().endswith(".pdf") and b"%PDF-" not in data[:1024]:
            raise ValueError("Содержимое не похоже на PDF.")
        if name.lower().endswith(".txt"):
            data.decode("utf-8-sig")
        with self._lock():
            if self.materials.is_symlink():
                raise ValueError("Недопустимая папка материалов.")
            self.materials.mkdir(parents=True, exist_ok=True)
            path = self.materials/name
            if path.is_symlink():
                raise ValueError("Недопустимый путь к файлу.")
            if path.exists():
                if _file_hash(path) == hashlib.sha256(data).hexdigest():
                    return "unchanged"
                # Исходник с тем же именем не перезаписывается с экрана загрузки.
                raise ValueError("Файл с таким именем уже есть. Для новой редакции используйте замену файла в локальной папке.")
            _atomic(path, data)
            return "added"

    def remove(self, name):
        name=_valid_name(name)
        with self._lock():
            if self.materials.is_symlink():
                raise ValueError("Недопустимая папка материалов.")
            path=self.materials/name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Документ не найден в библиотеке.")
            # Отключаем документ от поиска, но не удаляем последний экземпляр с диска.
            trash=self.store/"removed"/uuid.uuid4().hex
            trash.mkdir(parents=True)
            os.replace(path,trash/name)
            side=path.with_suffix(".url")
            if side.is_file() and not side.is_symlink():
                other=path.with_suffix(".txt" if path.suffix.lower()==".pdf" else ".pdf")
                if not other.exists():
                    os.replace(side,trash/side.name)
        return "removed"

    def source_bytes(self, name, sha256):
        name=_valid_name(name)
        if not isinstance(sha256,str) or not re.fullmatch(r"[a-f0-9]{64}",sha256):
            raise ValueError("Недопустимый идентификатор источника.")
        with self._lock():
            a=_read(self.active)
            if not any(d.get("name")==name and d.get("sha256")==sha256 for d in a.get("documents",[])):
                raise ValueError("Источник не относится к активному индексу.")
            path=self.materials/name
            if (self.materials.is_symlink() or path.is_symlink() or not path.is_file()
                    or path.resolve().parent!=self.materials.resolve()):
                raise ValueError("Источник больше недоступен.")
            fd=os.open(path,os.O_RDONLY|getattr(os,"O_BINARY",0)|getattr(os,"O_NOFOLLOW",0))
            with os.fdopen(fd,"rb") as stream:
                import stat
                info=os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_size>MAX_FILE:
                    raise ValueError("Неподходящий размер или тип файла.")
                data=stream.read(MAX_FILE+1)
            if len(data)>MAX_FILE or hashlib.sha256(data).hexdigest()!=sha256:
                raise ValueError("Источник изменился. Повторите поиск по обновлённому индексу.")
            return data

    def _pages(self, row, notes):
        path=self.materials/row["name"]
        if path.suffix.lower()==".txt":
            yield 0,path.read_text(encoding="utf-8-sig")
            return
        from pypdf import PdfReader
        reader=PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(f"{path.name}: PDF защищён паролем.")
        if len(reader.pages)>MAX_PAGES:
            raise ValueError(f"{path.name}: превышен лимит {MAX_PAGES} страниц.")
        blanks=[]
        for n,page in enumerate(reader.pages,1):
            raw=page.extract_text() or ""
            if not raw.strip(): blanks.append(n)
            yield n,raw
        if blanks:
            notes.append(f"{path.name}: без текстового слоя {len(blanks)} стр.; первая — {blanks[0]}. OCR не выполняется.")

    def _checked_collection(self, a):
        if not re.fullmatch(r"nav_e5_v1_[a-f0-9]{32}",a.get("generation","")):
            raise IndexSyncError("Некорректное имя активного поколения.")
        c=self._db().get_collection(a["generation"],embedding_function=None)
        meta=c.metadata or {}
        if meta.get("schema")!=SCHEMA or meta.get("model_id")!=self.model or meta.get("dimension")!=DIM or c.count()!=a["chunk_count"]:
            raise IndexSyncError("Активное поколение не прошло проверку модели, размерности или числа фрагментов.")
        return c

    def sync(self, force=False):
        with self._lock():
            return self._sync_locked(force)

    def _sync_locked(self, force):
        candidate = None
        published = False
        try:
            docs=self.snapshot()
            try:
                prior=_read(self.active)
            except (ValueError,TypeError):
                if not force or self.active.is_symlink():
                    raise IndexSyncError("Повреждён манифест активного индекса. Доступна ручная полная переиндексация.")
                # Перед ручным исправлением сохраняется точная копия повреждённого файла.
                _atomic(self.store/("damaged-active-"+uuid.uuid4().hex+".json"),self.active.read_bytes())
                prior={}
            if not force and self._matches(prior,docs):
                if prior.get("generation"):
                    self._checked_collection(prior)
                if _read(self.store/"last-error.json"):
                    _json(self.store/"last-error.json",{})
                return self.status()
            generation="nav_e5_v1_"+uuid.uuid4().hex
            meta={"schema":SCHEMA,"dimension":DIM,"model_id":self.model,"hnsw:space":"cosine"}
            c=self._db().create_collection(generation,metadata=meta,embedding_function=None)
            candidate = generation
            groups=defaultdict(list)
            for d in docs: groups[d["sha256"]].append(d)
            chunk_count=0; warnings=[]; warnings_by_hash={}; sample=None; first_id=None
            previous=None
            if (not force and prior.get("model_id")==self.model and prior.get("schema")==SCHEMA and prior.get("dimension")==DIM):
                previous=self._checked_collection(prior)
            def save(ids, texts, metadatas, embeddings=None):
                nonlocal chunk_count,sample,first_id
                if not ids: return
                vectors=_vectors(embeddings if embeddings is not None else self.encoder.embed_passages(texts), len(ids))
                c.add(ids=ids,documents=texts,metadatas=metadatas,embeddings=vectors)
                if sample is None:
                    sample=list(vectors[0]); first_id=ids[0]
                chunk_count+=len(ids)
            for digest,aliases in groups.items():
                row=aliases[0]
                common=dict(sha256=digest,title=row["name"],url=row["url"],
                            aliases=json.dumps([v["name"] for v in aliases],ensure_ascii=False))
                copied=0
                if previous is not None:
                    while True:
                        old=previous.get(where={"sha256":digest},limit=BATCH,offset=copied,include=["documents","embeddings","metadatas"])
                        if not old["ids"]: break
                        md=[dict(common,page=m["page"]) for m in old["metadatas"]]
                        save(old["ids"],old["documents"],md,old["embeddings"])
                        copied+=len(md)
                if copied:
                    old_warnings = prior.get("warnings_by_hash", {}).get(digest, [])
                    old_title = next((d["name"] for d in prior.get("documents",[]) if d["sha256"] == digest), row["name"])
                    warnings_by_hash[digest] = [w.replace(old_title+":",row["name"]+":",1) for w in old_warnings]
                    warnings.extend(warnings_by_hash[digest])
                    continue
                warning_start = len(warnings)
                count_before=chunk_count; ids=[]; texts=[]; metas=[]
                for page,raw in self._pages(row,warnings):
                    seen=set()
                    for text in chunks_for_page(raw):
                        if not text or text in seen: continue
                        seen.add(text)
                        key=hashlib.sha256(text.encode()).hexdigest()
                        ids.append(f"{digest}:{page}:{key}"); texts.append(text); metas.append(dict(common,page=page))
                        if len(ids)==BATCH:
                            save(ids,texts,metas);ids,texts,metas=[],[],[]
                save(ids,texts,metas)
                if count_before==chunk_count:
                    warnings.append(f"{row['name']}: ни одного текстового фрагмента.")
                warnings_by_hash[digest] = warnings[warning_start:]
            new=dict(schema=SCHEMA,model_id=self.model,dimension=DIM,generation=generation,
                     documents=docs,chunk_count=chunk_count,last_sync=_utc(),warnings=warnings,
                     warnings_by_hash=warnings_by_hash)
            c=self._checked_collection(new)
            if sample is not None:
                saved=c.get(ids=[first_id], include=["embeddings","documents","metadatas"])
                _vectors(saved["embeddings"],1)
                if (saved["ids"]!=[first_id] or not saved["documents"][0] or saved["metadatas"][0]["sha256"] not in groups
                        or not c.query(query_embeddings=[sample],n_results=1,include=[])["ids"][0]):
                    raise IndexSyncError("Контрольное чтение или поиск по новому индексу не прошли.")
            if self.snapshot()!=docs:
                raise IndexSyncError("Во время индексации изменились документы. Повторите синхронизацию.")
            if prior:
                _json(self.store/"previous.json",prior)
            _json(self.store/"last-error.json",{})
            _json(self.active,new)
            published = True
            return self.status()
        except Exception as exc:
            # Удаляется только созданный этой попыткой и заведомо неактивный кандидат.
            # Предыдущее опубликованное поколение и прежний 4096-индекс остаются на диске.
            if candidate and not published:
                try:
                    if _read(self.active).get("generation") != candidate:
                        self._db().delete_collection(candidate)
                except Exception:
                    pass
            detail=(str(exc).strip() or type(exc).__name__)[:500]
            _json(self.store/"last-error.json",dict(message=detail,time=_utc()))
            raise IndexSyncError(detail) from exc

    def query(self, question, limit=3, text_filter=None):
        q=" ".join(str(question).split())[:1000]
        if not q or limit<1: return []
        with self._lock():
            status=self._sync_locked(False)
            if not status["chunk_count"]: return []
            a=_read(self.active); c=self._checked_collection(a)
            vector=_vectors(self.encoder.embed_queries([q]),1)
            if text_filter is not None:
                # Номер лекции/раздела — точное условие. Небольшой локальный каталог
                # проверяется целиком: семантический top-k может пропустить нужный номер.
                import numpy as np
                query_vector=np.asarray(vector[0],dtype=np.float32)
                norm=float(np.linalg.norm(query_vector))
                matches=[]
                for off in range(0,status["chunk_count"],128):
                    rows=c.get(limit=128,offset=off,include=["documents","metadatas","embeddings"])
                    for key,txt,md,v in zip(rows["ids"],rows["documents"],rows["metadatas"],rows["embeddings"]):
                        if not text_filter(txt): continue
                        score=float(np.dot(query_vector,v)/max(norm*np.linalg.norm(v),1e-12))
                        matches.append(dict(doc=key,title=md["title"],page=int(md["page"]),text=txt,
                                            url=md["url"],score=score,sha256=md["sha256"]))
                if self.snapshot()!=a["documents"]:
                    raise IndexSyncError("Документы изменились во время поиска. Повторите вопрос.")
                matches.sort(key=lambda h:(-h["score"],h["title"],h["page"],h["doc"]))
                return [dict(h,id=str(i)) for i,h in enumerate(matches[:limit],1)]
            raw=c.query(query_embeddings=vector,n_results=min(max(limit*3,8),status["chunk_count"]),
                        include=["documents","metadatas","distances"])
            hits=[]
            for key,txt,md,distance in zip(raw["ids"][0],raw["documents"][0],raw["metadatas"][0],raw["distances"][0]):
                hits.append(dict(id=str(len(hits)+1),doc=key,title=md["title"],page=int(md["page"]),
                                 text=txt,url=md["url"],score=1.-float(distance),sha256=md["sha256"]))
            if self.snapshot()!=a["documents"]:
                raise IndexSyncError("Документы изменились во время поиска. Повторите вопрос.")
            return hits[:limit]
