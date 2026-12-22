"""Локальные экраны библиотеки и моделей. Публичный интерфейс их не вызывает."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit

import streamlit as st


def _fingerprint(status):
    return tuple((d["name"], d["sha256"], d.get("url", "")) for d in status.get("documents", ()))


class _Sync:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nav-docs")
        self.lock = Lock()
        self.job = None
        self.last = 0.0
        self.failed_signature = None
        self.error = ""

    def schedule(self, *, changed=False, force=False):
        with self.lock:
            if self.job is not None and not self.job.done():
                return False
            if not (changed or force) and monotonic() - self.last < 25:
                return False
            self.last = monotonic()
            self.job = self.pool.submit(self._run, force, changed)
            return True

    def _run(self, force, changed):
        import rag

        signature = None
        try:
            status = rag.library_status()
            if not force and (not status["dirty"] or not (status["document_count"] or status["generation"])):
                self.error = ""
                return
            signature = _fingerprint(status)
            if status["document_count"]:
                encoder_status = rag.library().encoder.status()
                signature = (signature, encoder_status["state"], encoder_status.get("message", ""))
                if not encoder_status["ready"]:
                    self.error = encoder_status["message"]
                    return
            if self.failed_signature == signature and not (changed or force):
                return
            rag.sync_documents(force=force)
            self.error = ""
            self.failed_signature = None
        except Exception as exc:
            self.error = str(exc)[:500] or "Не удалось обновить индекс."
            self.failed_signature = signature

    def active(self):
        return self.job is not None and not self.job.done()


@st.cache_resource
def _watcher():
    return _Sync()


@st.fragment(run_every="30s")
def auto_watch():
    _watcher().schedule()


def _status():
    import rag

    try:
        return rag.library_status()
    except Exception as exc:
        st.warning("Не удалось прочитать состояние библиотеки: " + str(exc)[:500])
        return None


def _indicator(s):
    if not s:
        return
    watcher = _watcher()
    if watcher.active():
        st.info("Идёт проверка документов и индекса…")
    elif watcher.error:
        st.warning("Синхронизация: " + watcher.error)
    elif not s["documents"] and not s["generation"]:
        st.info("Библиотека пока пуста. Добавьте первый PDF или TXT.")
    elif s["dirty"] or s["state"] == "error":
        st.warning(s["message"])
    else:
        st.info(s["message"])
    stamp = s["last_sync"] or "ещё не выполнялась"
    chunks = "Фрагментов в последнем проверенном индексе" if s["dirty"] else "Фрагментов в индексе"
    st.caption(f"Файлов: {s['document_count']} · Различных по содержимому: {s['unique_documents']} · "
               f"{chunks}: {s['chunk_count']} · Последняя успешная синхронизация: {stamp}")
    if s.get("warnings"):
        with st.expander("Замечания к последней индексации"):
            for warning in s["warnings"]:
                st.text(warning)


@st.fragment(run_every="6s")
def _live_status():
    _indicator(_status())


def knowledge():
    import rag

    _live_status()
    st.caption("Изменения проверяются, пока открыто приложение, и перед поиском. "
               "Из одинаковых файлов создаётся один набор фрагментов.")
    if note := st.session_state.pop("knowledge_notice", ""):
        st.info(note)
    with st.form("kb_upload", clear_on_submit=True):
        uploaded = st.file_uploader("Добавить документ", type=["pdf", "txt"], max_upload_size=64,
                                    help="PDF с текстовым слоем или TXT в UTF-8. До 64 МиБ.")
        if st.form_submit_button("Добавить в базу", type="primary"):
            if uploaded is None:
                st.warning("Выберите PDF или TXT.")
            else:
                try:
                    result = rag.store_document(uploaded.name, uploaded.getvalue())
                    st.session_state.knowledge_notice = (
                        "Такой файл уже есть; повторно он не добавлен." if result == "unchanged"
                        else "Документ добавлен. Состояние индекса показано выше."
                    )
                    _watcher().schedule(changed=True)
                    st.rerun()
                except (ValueError, OSError, RuntimeError) as exc:
                    st.warning(str(exc)[:500])
    s = _status()
    if not s:
        return
    names = [row["name"] for row in s["documents"]]
    if names:
        st.subheader("Документы в библиотеке", anchor=False)
        for row in s["documents"]:
            st.text(f"{row['name']}  ·  {row.get('bytes', 0) / 1024:.0f} КиБ")
        with st.expander("Исключить документ из поиска"):
            chosen = st.selectbox("Документ", names, index=None, placeholder="Выберите документ")
            if chosen:
                confirm = st.checkbox("Исключить выбранный файл из базы", key="agree_remove_" + chosen)
                st.caption("Файл и его копия для восстановления не публикуются. Удалённый материал не участвует в новых ответах.")
                if st.button("Исключить", disabled=not confirm, key="remove_one"):
                    try:
                        rag.remove_document(chosen)
                        st.session_state.pop("rag_response", None)
                        st.session_state.knowledge_notice = "Документ исключён. Сохранена локальная копия для восстановления."
                        _watcher().schedule(changed=True)
                        st.rerun()
                    except (ValueError, OSError, RuntimeError) as exc:
                        st.warning(str(exc)[:500])
    if st.button("Переиндексировать вручную", help="Заново строит индекс. Предыдущая версия сохраняется до проверки новой."):
        if _watcher().schedule(force=True):
            st.info("Запущена полная проверка индекса. Дождитесь обновления статуса.")
        else:
            st.info("Индекс уже обновляется. После завершения кнопку можно нажать снова.")


def materials_question():
    import rag

    st.caption("Ответ по документам хранится в текущем сеансе. Без Qwen доступны найденные цитаты, если установлена E5.")
    with st.form("ask_documents"):
        q = st.text_input("Вопрос по учебным материалам", max_chars=1000,
                          placeholder="Например, что такое модель бизнес-процесса?")
        submitted = st.form_submit_button("Найти в материалах", type="primary")
    if submitted:
        st.session_state.pop("rag_response", None)
        if not q.strip():
            st.info("Введите вопрос по учебным материалам.")
            return
        try:
            with st.spinner("Поиск по локальной библиотеке…"):
                result = rag.answer_materials(q.strip())
                status = rag.library_status()
            st.session_state.rag_response = (q.strip(), _fingerprint(status), status["generation"], result)
        except Exception as exc:
            st.warning("Поиск сейчас недоступен: " + str(exc)[:500])
            return
    saved = st.session_state.get("rag_response")
    if not saved:
        return
    question, snapshot, generation, result = saved
    s = _status()
    if not s:
        return
    if snapshot != _fingerprint(s) or generation != s["generation"] or s["dirty"] and result.get("sources"):
        st.info("Библиотека изменилась. Повторите поиск, чтобы получить актуальные источники.")
        return
    st.caption("Вопрос: " + question)
    st.text(result["answer"])
    st.caption(result["status"])
    for row in result.get("sources", []):
        page = f", с. {row['page']}" if row.get("page") else ""
        with st.expander(f"[{row['id']}] {row['title']}{page}", expanded=True):
            st.text(row["text"])
            target = row.get("url") or ""
            try:
                address = urlsplit(target)
                if address.scheme in {"http", "https"} and address.hostname:
                    st.link_button("Открыть источник", target)
            except ValueError:
                pass
            # Выдаётся ровно та редакция документа, из которой получена цитата.
            current = next((d for d in s["documents"] if d["name"] == row["title"]), None)
            checksum = row.get("sha256")
            if current and checksum and current["sha256"] == checksum:
                filename = current["name"]
                def download(name=filename, expected=checksum):
                    return rag.source_bytes(name, expected)

                st.download_button(
                    "Скачать источник", data=download, file_name=filename,
                    mime="application/pdf" if filename.lower().endswith(".pdf") else "text/plain",
                    key=f"download_source_{row['doc']}_{row['id']}", on_click="ignore",
                    help="Локальный исходник. Если файл изменился, повторите поиск.",
                )
            else:
                st.caption("Исходный файл изменился или больше не доступен. Повторите поиск.")



def models(model, qwen_enabled):
    from llm import _read_local
    import rag

    st.subheader("Подготовка ответа · Qwen", anchor=False)
    if qwen_enabled:
        try:
            result = _read_local("/api/tags", timeout=1)
            if not isinstance(result, dict) or not isinstance(result.get("models"), list):
                raise ValueError("Неверный формат списка моделей.")
            installed = [str(row.get("name") or row.get("model")) for row in result["models"]
                         if isinstance(row, dict) and (row.get("name") or row.get("model"))]
            st.write("Ollama отвечает. " + (f"Модель {model} установлена." if model in installed else f"Модель {model} не найдена."))
            st.caption("Модели Ollama: " + (", ".join(installed) or "нет установленных моделей"))
        except (OSError, ValueError):
            st.info("Ollama недоступна на этом компьютере. Каталог и маршруты работают; с E5 доступны цитаты из документов.")
    else:
        st.info("Qwen отключена настройкой запуска. Запрос к Ollama не выполняется.")
    st.subheader("Поиск по тексту · E5", anchor=False)
    try:
        encoder = rag.library().encoder
        probe = st.button("Проверить эмбеддинг E5", help="Вычисляет вектор тестовой фразы без отправки данных в сеть.")
        report = encoder.status(probe=probe)
        st.write(report["message"])
        st.caption(f"Модель: {report['model_id']} · Размерность: {report['dimension']}.")
    except (OSError, RuntimeError, ImportError, ValueError) as exc:
        st.warning("E5 недоступна: " + str(exc)[:500])
    st.subheader("Индекс учебных материалов", anchor=False)
    _indicator(_status())
