import json, hashlib
from pathlib import Path

from local_privacy import configure

class ChromaSearch:
    """Символьные векторы TF-IDF вычисляются локально, без загрузки модели."""
    def __init__(self, catalog: dict, path: str | Path | None = None):
        configure()
        import chromadb
        from chromadb.config import Settings
        from sklearn.feature_extraction.text import TfidfVectorizer
        courses = {row["id"]:row for row in catalog["courses"]}
        self.ids = sorted(courses)
        self.texts = [f'{courses[k]["title"]}. {courses[k]["topic"]}. {courses[k]["note"]}'.strip() for k in self.ids]
        # Название учитывается дважды в поисковом векторе, но не в выдаваемом фрагменте.
        vector_texts = [f'{courses[k]["title"]}. {courses[k]["title"]}. {v} {" ".join(courses[k]["authors"])}' for k,v in zip(self.ids,self.texts)]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True)
        vectors = self.vectorizer.fit_transform(vector_texts)
        fingerprint = hashlib.sha256(json.dumps([2,catalog["courses"]], sort_keys=True,
                                                ensure_ascii=False).encode()).hexdigest()[:16]
        self.client = (chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
                       if path is None else chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False)))
        self.collection = self.client.get_or_create_collection("academic_"+fingerprint,
                            metadata={"hnsw:space":"cosine"}, embedding_function=None)
        if self.collection.count() != len(self.ids):
            self.collection.upsert(ids=self.ids, documents=self.texts, embeddings=vectors.toarray().tolist(),
               metadatas=[{"source":str(courses[k]["url"] or catalog["plan"]), "title":str(courses[k]["title"])} for k in self.ids])

    def search(self, query: str, k: int=3) -> list[dict]:
        if not query.strip() or k < 1:
            return []
        v = self.vectorizer.transform([query])
        if v.nnz == 0: return []
        res = self.collection.query(query_embeddings=v.toarray().tolist(), n_results=min(k,len(self.ids)),
                                    include=["documents","distances","metadatas"])
        return [{"id":cid,"text":txt,"source":meta["source"],"score":round(1-float(dist),4)}
                for cid,txt,dist,meta in zip(res["ids"][0],res["documents"][0],res["distances"][0],res["metadatas"][0])]




    def passage(self,key,hits):
        for hit in hits:
            if hit["id"]==key:
                return hit["text"]
        return self.collection.get(ids=[key],include=["documents"])["documents"][0]
