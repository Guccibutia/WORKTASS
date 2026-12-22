from navigator import load
from search import ChromaSearch


def main():
    # Только публичный каталог учебного плана, не библиотека документов.
    from local_privacy import configure
    configure()
    import chromadb

    print("\n" + "=" * 75)
    print("              АНАЛИЗ ВЕКТОРНОЙ БАЗЫ ДАННЫХ CHROMADB")
    print("=" * 75)

    # 1. Загрузка данных и создание векторной базы
    data = load()
    db = ChromaSearch(data)
    collection = db.collection

    print("\n1. ОБЩАЯ ИНФОРМАЦИЯ")
    print("-" * 75)
    print("Версия ChromaDB:", chromadb.__version__)
    print("Название коллекции:", collection.name)
    print("Количество документов:", collection.count())
    print("Метаданные:", collection.metadata)
    print("Метрика расстояния: Cosine")

    # 2. Получение содержимого коллекции
    rows = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    features = db.vectorizer.get_feature_names_out()

    print("\n2. СТРУКТУРА ВЕКТОРНОЙ БАЗЫ")
    print("-" * 75)

    for i in range(len(rows["ids"])):
        vector = rows["embeddings"][i]
        metadata = rows["metadatas"][i]
        document = rows["documents"][i]

        nonzero = [
            (features[j], float(vector[j]))
            for j in range(len(vector))
            if abs(float(vector[j])) > 1e-12
        ]

        top_features = sorted(
            nonzero,
            key=lambda x: abs(x[1]),
            reverse=True
        )[:10]

        print("\n" + "=" * 75)
        print(f"ДОКУМЕНТ № {i + 1}")
        print("=" * 75)

        print("ID:", rows["ids"][i])
        print("Название:", metadata["title"])
        print("Источник:", metadata["source"])
        print("Текст:", document[:300])

        print("\nХАРАКТЕРИСТИКИ ВЕКТОРА")
        print("Размерность:", len(vector))
        print("Количество ненулевых признаков:", len(nonzero))
        print("Количество нулевых признаков:",
              len(vector) - len(nonzero))

        print("\n10 НАИБОЛЕЕ ЗНАЧИМЫХ TF-IDF ПРИЗНАКОВ")

        for term, weight in top_features:
            print(f"  {term:<25} {weight:.6f}")

    # 3. Проверка векторного поиска
    print("\n\n" + "=" * 75)
    print("3. ТЕСТИРОВАНИЕ ВЕКТОРНОГО ПОИСКА")
    print("=" * 75)

    queries = [
        "Что нужно знать перед изучением машинного обучения?",
        "Какие дисциплины связаны с базами данных?",
        "Какие предметы относятся к управлению бизнес-процессами?"
    ]

    for query_number, query in enumerate(queries, 1):
        print("\n" + "-" * 75)
        print(f"ТЕСТОВЫЙ ЗАПРОС № {query_number}")
        print("-" * 75)
        print("Запрос:", query)

        results = db.search(query, k=5)

        if not results:
            print("Подходящие документы не найдены.")
            continue

        print("\nРЕЗУЛЬТАТЫ ПОИСКА:")

        for rank, item in enumerate(results, 1):
            print(f"\n{rank}. {item['text'][:250]}")
            print("ID документа:", item["id"])
            print("Косинусное сходство:", item["score"])
            print("Источник:", item["source"])

    # 4. Итоговая информация
    print("\n\n" + "=" * 75)
    print("4. ИТОГИ ПРОВЕРКИ")
    print("=" * 75)

    print("Количество документов:", collection.count())
    print("Размерность векторов:", len(rows["embeddings"][0]))
    print("Векторизация: TF-IDF")
    print("Символьные n-граммы: от 3 до 5")
    print("Векторная база: ChromaDB")
    print("Метрика поиска: Cosine Similarity")
    print("Количество тестовых запросов:", len(queries))

    print("\nПроверка завершена успешно.")
    print("=" * 75)


if __name__ == "__main__":
    main()
