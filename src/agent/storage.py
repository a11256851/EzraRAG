import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple
import uuid

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import torch

current_dir = Path(__file__).parent
EMBEDDING_MODEL_CACHE_PATH = current_dir / "embedding_models"
RERANKER_MODEL_CACHE_PATH = current_dir / "reranker_models"
CHROMA_PATH = current_dir / "chromaDB"
SPARSE_PATH = current_dir / "sparse"
BM25_PATH = SPARSE_PATH / "bm25_index.pkl"
CORPUS_PATH = SPARSE_PATH / "corpus_list.pkl"
METADATA_PATH = SPARSE_PATH / "metadata_list.pkl"
LEGACY_METADATA_PATH = SPARSE_PATH / "metadaat_list.pkl"  # 相容舊檔名


class E5EmbeddingFunction(EmbeddingFunction):
    def __init__(self, model_name: str = "intfloat/multilingual-e5-large"):
        print(f"[Embedding] Loading model: {model_name}...")
        self.model = SentenceTransformer(
            model_name, cache_folder=str(EMBEDDING_MODEL_CACHE_PATH)
        )

    def encode_queries(self, queries):
        return self.model.encode(
            [f"query: {q}" for q in queries], normalize_embeddings=True
        ).tolist()

    def encode_documents(self, docs):
        return self.model.encode(
            [f"passage: {d}" for d in docs], normalize_embeddings=True
        ).tolist()

    def __call__(self, input: Documents) -> Embeddings:
        return self.encode_documents(input)


class BGEReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        print(f"[Reranker] Loading model: {model_name}...")
        RERANKER_MODEL_CACHE_PATH.mkdir(parents=True, exist_ok=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        model_kwargs = {"cache_dir": str(RERANKER_MODEL_CACHE_PATH)}
        if device == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

        self.model = CrossEncoder(
            model_name,
            max_length=1024,
            device=device,
            model_kwargs=model_kwargs,
        )
        print(f"[Reranker] Model loaded on {device}.")

    def rerank(
        self,
        query: str,
        chunks: List[str],
        sources: List[Dict[str, Any]],
        topK: int = 5,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        if not chunks:
            return [], []

        pairs = [(query, chunk) for chunk in chunks]
        scores = self.model.predict(pairs, show_progress_bar=False)

        ranked = sorted(
            zip(chunks, sources, scores),
            key=lambda x: float(x[2]),
            reverse=True,
        )[:topK]

        reranked_chunks = [item[0] for item in ranked]
        reranked_sources = [item[1] for item in ranked]
        return reranked_chunks, reranked_sources


class VectorDBManager:
    def __init__(self, collection_name: str = "4rag"):
        self.embedding_function = E5EmbeddingFunction()
        CHROMA_PATH.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )
        print(
            f"[VectorDB] Initialized. Already loaded {self.collection.count()} chunks."
        )

    def store(self, chunks, metadatas, ids):
        try:
            self.collection.add(documents=chunks, metadatas=metadatas, ids=ids)
        except Exception as e:
            print(f"[Error][VectorDB] Failed to update vector DB: {e}")
            return False
        return True

    def retrieve(
        self, query: str, topK: int = 5
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        total_count = self.collection.count()
        if total_count == 0:
            return [], []

        actual_k = min(topK, total_count)
        query_vec = self.embedding_function.encode_queries([query])
        results = self.collection.query(
            query_embeddings=query_vec,
            n_results=actual_k,
        )
        if results["documents"] and results["documents"][0]:
            return results["documents"][0], results["metadatas"][0]
        return [], []


class SparseManager:
    def __init__(self):
        self._chunks: List[str] = []
        self._metadatas: List[Dict[str, Any]] = []
        self._bm25 = None
        SPARSE_PATH.mkdir(parents=True, exist_ok=True)

        if BM25_PATH.exists() and CORPUS_PATH.exists():
            try:
                with open(BM25_PATH, "rb") as f:
                    self._bm25 = pickle.load(f)
                with open(CORPUS_PATH, "rb") as f:
                    self._chunks = pickle.load(f)

                meta_file = (
                    METADATA_PATH
                    if METADATA_PATH.exists()
                    else LEGACY_METADATA_PATH
                )
                if meta_file.exists():
                    with open(meta_file, "rb") as f:
                        self._metadatas = pickle.load(f)

                # 【自動修復舊資料】若先前因 Bug 導致 _metadatas 為空，自動補齊對應長度並寫回
                if len(self._metadatas) != len(self._chunks):
                    print(
                        f"[SparseDB] Repairing metadata alignment ({len(self._metadatas)} -> {len(self._chunks)} chunks)..."
                    )
                    self._metadatas = [
                        {"source": "unknown", "article": ""}
                        for _ in self._chunks
                    ]
                    with open(METADATA_PATH, "wb") as f:
                        pickle.dump(self._metadatas, f)

                print(
                    f"[SparseDB] Loaded existing BM25 index with {len(self._chunks)} chunks."
                )
            except Exception as e:
                print(f"[Warning][SparseDB] Failed to load existing index: {e}.")

    @property
    def chunks(self):
        return self._chunks

    def store(self, chunks: List[str], metadatas: List[Dict[str, Any]]):
        try:
            self._chunks = self._chunks + chunks
            self._metadatas = self._metadatas + metadatas
            print(f"[SparseDB] Tokenizing {len(self._chunks)} chunks using jieba...")
            tokenized_chunks = [list(jieba.cut(chunk)) for chunk in self._chunks]
            self._bm25 = BM25Okapi(tokenized_chunks)

            with open(BM25_PATH, "wb") as f:
                pickle.dump(self._bm25, f)
            with open(CORPUS_PATH, "wb") as f:
                pickle.dump(self._chunks, f)
            with open(METADATA_PATH, "wb") as f:
                pickle.dump(self._metadatas, f)
            print("[SparseDB] BM25 index successfully updated and saved.")
        except Exception as e:
            print(f"[Error][SparseDB] Failed to update BM25: {e}")
            return False
        return True

    def retrieve(
        self, query: str, topK: int = 5
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        if not self._bm25 or not self._chunks:
            return [], []
        tokenized_query = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokenized_query)
        rank = sorted(
            zip(self._chunks, self._metadatas, scores),
            key=lambda x: x[2],
            reverse=True,
        )[:topK]

        res_chunks = []
        res_sources = []
        for chunk, meta, score in rank:
            if score > 0:
                res_chunks.append(chunk)
                res_sources.append(meta)
        return res_chunks, res_sources


class RetrievalManager:
    def __init__(self, use_reranker: bool = True):
        self.dense = VectorDBManager()
        self.sparse = SparseManager()
        self.use_reranker = use_reranker
        self.reranker = BGEReranker() if use_reranker else None

    def store(self, chunks, metadata):
        if not chunks or len(chunks) == 0:
            return "Error: can't extract text from all files."

        ids = [str(uuid.uuid4()) for _ in chunks]
        if not self.dense.store(chunks, metadata, ids):
            return "Failed to update vector DB."
        if not self.sparse.store(chunks, metadata):
            return "Failed to update BM25, but successfully update vector DB."

        return "Success."

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_lists: List[Tuple[List[str], List[Dict]]], k: int = 60
    ) -> Tuple[List[str], List[Dict]]:
        scores = {}
        source_map = {}

        for chunks, sources in ranked_lists:
            for rank, (doc_content, source) in enumerate(
                zip(chunks, sources), start=1
            ):
                if doc_content not in scores:
                    scores[doc_content] = 0.0
                    source_map[doc_content] = source
                scores[doc_content] += 1.0 / (k + rank)

        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        fused_chunks = [doc for doc, _ in fused]
        fused_sources = [source_map[doc] for doc in fused_chunks]
        return fused_chunks, fused_sources

    def retrieve(
        self, message: str, topK: int = 5, rerank_pool: int = 15
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        # 1. 粗召回階段：BM25 與 E5 各抓 candidate_k 筆進行 RRF 融合
        candidate_k = max(rerank_pool, topK * 3)

        relevant_chunks_sparse, source_sparse = self.sparse.retrieve(
            query=message, topK=candidate_k
        )
        relevant_chunks_dense, source_dense = self.dense.retrieve(
            query=message, topK=candidate_k
        )

        fused_chunks, fused_sources = self._reciprocal_rank_fusion(
            [
                (relevant_chunks_sparse, source_sparse),
                (relevant_chunks_dense, source_dense),
            ]
        )

        # 【新增】依 (source, article) 去重，避免重複的 Part 佔用 Rerank 與 Top-K 名額
        dedup_chunks: List[str] = []
        dedup_sources: List[Dict[str, Any]] = []
        seen_keys = set()

        for chunk, meta in zip(fused_chunks, fused_sources):
            key = (meta.get("source", ""), meta.get("article", ""))
            # 若兩者皆空則退回用內容前 100 字當 key
            if not any(key):
                key = chunk[:100]
            if key not in seen_keys:
                seen_keys.add(key)
                dedup_chunks.append(chunk)
                dedup_sources.append(meta)

        # 2. 精排階段：取去重後前 rerank_pool 筆送入 BGE-Reranker-v2-m3 重排序
        if self.use_reranker and self.reranker is not None:
            candidates_chunks = dedup_chunks[:rerank_pool]
            candidates_sources = dedup_sources[:rerank_pool]
            return self.reranker.rerank(
                query=message,
                chunks=candidates_chunks,
                sources=candidates_sources,
                topK=topK,
            )

        return dedup_chunks[:topK], dedup_sources[:topK]
    """def retrieve(
        self, message: str, topK: int = 5, rerank_pool: int = 15
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        # 1. 粗召回階段：BM25 與 E5 各抓 candidate_k 筆進行 RRF 融合去重
        candidate_k = max(rerank_pool, topK * 3)

        relevant_chunks_sparse, source_sparse = self.sparse.retrieve(
            query=message, topK=candidate_k
        )
        relevant_chunks_dense, source_dense = self.dense.retrieve(
            query=message, topK=candidate_k
        )

        fused_chunks, fused_sources = self._reciprocal_rank_fusion(
            [
                (relevant_chunks_sparse, source_sparse),
                (relevant_chunks_dense, source_dense),
            ]
        )

        # 2. 精排階段：取 RRF 前 rerank_pool 筆送入 BGE-Reranker-v2-m3 重排序
        if self.use_reranker and self.reranker is not None:
            candidates_chunks = fused_chunks[:rerank_pool]
            candidates_sources = fused_sources[:rerank_pool]
            return self.reranker.rerank(
                query=message,
                chunks=candidates_chunks,
                sources=candidates_sources,
                topK=topK,
            )

        return fused_chunks[:topK], fused_sources[:topK]"""

    def clear(self) -> str:
        errors = []

        try:
            collection_name = self.dense.collection.name
            self.dense.client.delete_collection(name=collection_name)
            self.dense.collection = self.dense.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.dense.embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            print("[VectorDB] Collection cleared and re-created successfully.")
        except Exception as e:
            errors.append(f"VectorDB clear error: {e}")

        try:
            self.sparse._chunks = []
            self.sparse._metadatas = []
            self.sparse._bm25 = None

            for p in [BM25_PATH, CORPUS_PATH, METADATA_PATH, LEGACY_METADATA_PATH]:
                if p.exists():
                    p.unlink()

            print("[SparseDB] BM25 index and corpus files deleted successfully.")
        except Exception as e:
            errors.append(f"SparseDB clear error: {e}")

        if errors:
            return f"Clear completed with errors: {'; '.join(errors)}"
        return "Success. All databases have been completely cleared."