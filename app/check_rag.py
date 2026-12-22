"""Локальная диагностика библиотеки; ничего не записывает в публичную папку docs."""
from __future__ import annotations

import argparse
import os
import sys


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sync", action="store_true", help="синхронизировать библиотеку")
    cli.add_argument("--force", action="store_true", help="пересчитать эмбеддинги всех материалов")
    cli.add_argument("--question", help="задать вопрос локальной библиотеке")
    cli.add_argument("--no-qwen", action="store_true", help="использовать E5 без генерации")
    cli.add_argument("--show-sources", action="store_true", help="вывести ответ и фрагменты в этот терминал")
    args = cli.parse_args(argv)
    from local_privacy import configure
    configure()
    os.environ["NAVIGATOR_LOCAL"] = "1"
    if args.no_qwen:
        os.environ["NAVIGATOR_ENABLE_OLLAMA"] = "0"
    else:
        os.environ.setdefault("NAVIGATOR_ENABLE_OLLAMA", "1")
    import rag

    try:
        if args.sync or args.force:
            rag.sync_documents(force=args.force)
        status = rag.library_status()
        print(f"Библиотека: {status['message']}")
        print(f"Документов: {status['document_count']}; фрагментов в индексе: {status['chunk_count']}.")
        print(f"Размерность: {status['dimension']}. Последняя синхронизация: {status.get('last_sync') or 'не проводилась'}.")
        if args.question:
            result = rag.answer_materials(args.question)
            refs = result.get("sources") or []
            print(f"Режим: {result['mode']}. Источников: {len(refs)}.")
            if args.show_sources:
                print(result.get("answer", ""))
                for item in refs:
                    page = f", с. {item['page']}" if item.get("page") else ""
                    print(f"[{item['id']}] {item['title']}{page}: {item['text']}")
            return 0 if result["mode"] in {"extractive", "qwen"} and refs else 1
        return int(status.get("state") in {"error", "unavailable"})
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Проверка не завершена: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
