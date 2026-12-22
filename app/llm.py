import json, re, urllib.request
from typing import Any

class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The local service cannot redirect requests outside loopback."""

    def redirect_request(self, *args, **kwargs):
        return None


def _read_local(path, *, timeout, body=None):
    request=urllib.request.Request("http://127.0.0.1:11434"+path,body,
                                   {"Content-Type":"application/json"} if body is not None else {})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
    with opener.open(request,timeout=timeout) as response:
        raw=response.read(65537)
    if len(raw)>65536:
        raise ValueError("Локальный сервис вернул слишком большой ответ.")
    return json.loads(raw)


def ollama_model_available(model: str, *, timeout: float=.8) -> bool:
    data=_read_local("/api/tags",timeout=timeout)
    if not isinstance(data,dict) or not isinstance(data.get("models"),list):
        return False
    return any(isinstance(row,dict) and model in (row.get("name"),row.get("model"))
               for row in data["models"])


def ollama_answer(model: str, question: str, snippets: list[dict], *, timeout: float=45) -> str:
    """Fixed loopback service, no remote URLs or implicit model downloads."""
    model = model.strip()
    if not model or not re.fullmatch(r"[a-zA-Z0-9_./:-]{1,120}",model): raise ValueError("Проверьте имя установленной модели.")
    if not snippets:
        raise ValueError("Для объяснения нужны карточки каталога.")
    by_id = {row["id"]: row for row in snippets}
    choices = [(s["text"],[s["id"]]) for s in snippets][:8]
    # Generate only an evidence index. A citation alone cannot validate a paraphrase.
    options = "\n".join(f"{i}. {row.get('label', row['text'])[:100]}" for i,row in enumerate(snippets[:8],1))
    body = {
        "model": model, "stream": False, "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": 14, "num_ctx": 768,
                    "num_thread": 2, "num_gpu": 0},
        "prompt": f"{question[:350]}\n{options}\nВыбери основание. JSON.",
        "format": {"type": "object", "properties": {"n": {"type": "integer",
                   "enum": list(range(1, len(choices)+1))}}, "required": ["n"],
                   "additionalProperties": False}
    }
    obj=_read_local("/api/generate",timeout=timeout,body=json.dumps(body).encode())
    try:
        parsed = json.loads(obj["response"])
        if not isinstance(parsed, dict) or set(parsed) != {"n"}:
            raise ValueError
        index = parsed["n"]
        if type(index) is not int or not 1 <= index <= len(choices):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise ValueError("Модель не выбрала подтверждённое основание.") from None
    text, ids = choices[index-1]
    cited = text + " " + " ".join(f"[{key}]" for key in ids)
    return validate_ollama_answer(json.dumps({"answer": cited, "sources": ids}), set(by_id))


def validate_ollama_answer(raw: Any, allowed: set[str]) -> str:
    """Check structure and citation IDs, not semantic truth of free text."""
    try:
        obj = json.loads(raw)
    except (ValueError,TypeError):
        raise ValueError("Модель вернула ответ не в ожидаемом формате.") from None
    if not isinstance(obj, dict) or set(obj) != {"answer","sources"}:
        raise ValueError("Модель вернула некорректную структуру.")
    answer, ids = obj["answer"], obj["sources"]
    if not isinstance(answer,str) or not answer.strip() or len(answer)>3000:
        raise ValueError("Модель вернула пустой или слишком длинный ответ.")
    if not isinstance(ids,list) or not all(isinstance(value,str) for value in ids):
        raise ValueError("Модель вернула некорректные ссылки.")
    ids = set(ids)
    inline = set(re.findall(r"\[([^\[\]\n]+)\]",answer))
    if answer.strip().rstrip(".").casefold() == "в каталоге нет данных" and not ids and not inline:
        return answer.strip()
    if not ids or not ids <= allowed or inline != ids:
        raise ValueError("Не все ссылки модели совпали с найденными карточками.")
    return answer.strip()



