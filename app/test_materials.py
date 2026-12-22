"""Ручная проверка источников на собственной библиотеке; результаты остаются в терминале."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("questions", nargs="+", help="вопросы, ответ на которые есть в выбранной библиотеке")
    cli.add_argument("--search", action="store_true", help="проверять поиск без генерации Qwen")
    args = cli.parse_args(argv)
    from local_privacy import configure
    configure()
    os.environ["NAVIGATOR_LOCAL"] = "1"
    if args.search:
        os.environ["NAVIGATOR_ENABLE_OLLAMA"] = "0"
    else:
        os.environ.setdefault("NAVIGATOR_ENABLE_OLLAMA", "1")
    import rag

    failures = 0
    for number, question in enumerate(args.questions, 1):
        try:
            result = rag.answer_materials(question)
            refs = result.get("sources") or []
            docs = {doc["name"] for doc in rag.library_status()["documents"]}
            valid = result.get("mode") in {"extractive", "qwen"} and bool(refs)
            for ref in refs:
                title, page = ref["title"], ref["page"]
                valid &= (title in docs and bool(ref.get("text", "").strip())
                          and isinstance(page, int)
                          and (page >= 1 if Path(title).suffix.lower() == ".pdf" else page == 0))
            print(f"Вопрос {number}: {result.get('mode')}; источников: {len(refs)}; "
                  f"метаданные {'сверены' if valid else 'не подтверждены'}.")
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            print(f"Вопрос {number}: проверка не завершена ({exc}).")
            valid = False
        failures += not valid
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
