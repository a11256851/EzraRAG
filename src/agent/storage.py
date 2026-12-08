from pathlib import Path
import pickle
import shutil
from typing import Any, Dict, List, Optional, Tuple
import uuid

import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
import torch

from .parser import PAGE_IMAGES_DIR, get_page_image_dir

current_dir = Path(__file__).parent
EMBEDDING_MODEL_CACHE_PATH = current_dir / "embedding_models"
RERANKER_MODEL_CACHE_PATH = current_dir / "reranker_models"
CHROMA_PATH = current_dir / "chromaDB"
SPARSE_PATH = current_dir / "sparse"
BM25_PATH = SPARSE_PATH / "bm25_index.pkl"
CORPUS_PATH = SPARSE_PATH / "corpus_list.pkl"
METADATA_PATH = SPARSE_PATH / "metadata_list.pkl"
LEGACY_METADATA_PATH = SPARSE_PATH / "metadaat_list.pkl"  # 相容舊檔名

# 永久原始檔案與轉換後 Markdown 儲存目錄
DATA_DIR = current_dir / "data"
RAW_FILES_DIR = DATA_DIR / "raw_files"
PARSED_MD_DIR = DATA_DIR / "parsed_md"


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

    def source_exists(self, source: str) -> bool:
        try:
            res = self.collection.get(where={"source": source}, limit=1, include=[])
            return bool(res and res.get("ids"))
        except Exception as e:
            print(f"[Warning][VectorDB] source_exists check failed for {source}: {e}")
            return False

    def delete_by_source(self, source: str) -> int:
        try:
            existing = self.collection.get(where={"source": source}, include=[])
            ids_to_delete = existing.get("ids", []) if existing else []
            if ids_to_delete:
                self.collection.delete(where={"source": source})
            print(
                f"[VectorDB] Deleted {len(ids_to_delete)} chunk(s) for source '{source}'."
            )
            return len(ids_to_delete)
        except Exception as e:
            print(f"[Error][VectorDB] Failed to delete source '{source}': {e}")
            raise

    def retrieve(
        self,
        query: str,
        topK: int = 5,
        sources: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        total_count = self.collection.count()
        if total_count == 0:
            return [], []

        where_filter = None
        if sources:
            clean_sources = [s.strip() for s in sources if s and s.strip()]
            if not clean_sources:
                return [], []
            if len(clean_sources) == 1:
                where_filter = {"source": clean_sources[0]}
            else:
                where_filter = {"source": {"$in": clean_sources}}

        actual_k = min(topK, total_count)
        query_vec = self.embedding_function.encode_queries([query])
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": query_vec,
            "n_results": actual_k,
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        results = self.collection.query(**query_kwargs)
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

    def _rebuild_and_persist(self):
        if not self._chunks:
            self._bm25 = None
            for p in [BM25_PATH, CORPUS_PATH, METADATA_PATH, LEGACY_METADATA_PATH]:
                if p.exists():
                    p.unlink()
            print("[SparseDB] Corpus is empty; cleared BM25 index files.")
            return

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

    def store(self, chunks: List[str], metadatas: List[Dict[str, Any]]):
        try:
            self._chunks = self._chunks + chunks
            self._metadatas = self._metadatas + metadatas
            self._rebuild_and_persist()
        except Exception as e:
            print(f"[Error][SparseDB] Failed to update BM25: {e}")
            return False
        return True

    def source_exists(self, source: str) -> bool:
        return any(meta.get("source") == source for meta in self._metadatas)

    def delete_by_source(self, source: str) -> int:
        try:
            kept_chunks = []
            kept_metadatas = []
            deleted_count = 0

            for chunk, meta in zip(self._chunks, self._metadatas):
                if meta.get("source") == source:
                    deleted_count += 1
                else:
                    kept_chunks.append(chunk)
                    kept_metadatas.append(meta)

            if deleted_count > 0:
                self._chunks = kept_chunks
                self._metadatas = kept_metadatas
                self._rebuild_and_persist()

            print(
                f"[SparseDB] Deleted {deleted_count} chunk(s) for source '{source}'."
            )
            return deleted_count
        except Exception as e:
            print(f"[Error][SparseDB] Failed to delete source '{source}': {e}")
            raise

    def retrieve(
        self,
        query: str,
        topK: int = 5,
        sources: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        if not self._bm25 or not self._chunks:
            return [], []

        target_sources = None
        if sources:
            target_sources = {s.strip() for s in sources if s and s.strip()}
            if not target_sources:
                return [], []

        tokenized_query = list(jieba.cut(query))
        scores = self._bm25.get_scores(tokenized_query)

        candidates = []
        for chunk, meta, score in zip(self._chunks, self._metadatas, scores):
            if score <= 0:
                continue
            if target_sources is not None and meta.get("source") not in target_sources:
                continue
            candidates.append((chunk, meta, score))

        rank = sorted(candidates, key=lambda x: x[2], reverse=True)[:topK]

        res_chunks = [item[0] for item in rank]
        res_sources = [item[1] for item in rank]
        return res_chunks, res_sources


class RetrievalManager:
    def __init__(self, use_reranker: bool = True):
        RAW_FILES_DIR.mkdir(parents=True, exist_ok=True)
        PARSED_MD_DIR.mkdir(parents=True, exist_ok=True)
        PAGE_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

        self.dense = VectorDBManager()
        self.sparse = SparseManager()
        self.use_reranker = use_reranker
        self.reranker = BGEReranker() if use_reranker else None

    def document_exists(self, filename: str) -> bool:
        """檢查文件是否已存在於永久目錄（raw_files / parsed_md）或任一索引庫中"""
        stem = Path(filename).stem
        raw_exists = (RAW_FILES_DIR / filename).exists()
        md_exists = (PARSED_MD_DIR / f"{stem}.md").exists()
        db_exists = self.dense.source_exists(filename) or self.sparse.source_exists(
            filename
        )
        return raw_exists or md_exists or db_exists

    def store(self, chunks, metadata):
        if not chunks or len(chunks) == 0:
            return "Error: can't extract text from all files."

        ids = [str(uuid.uuid4()) for _ in chunks]
        if not self.dense.store(chunks, metadata, ids):
            return "Failed to update vector DB."
        if not self.sparse.store(chunks, metadata):
            # 若 BM25 寫入失敗，同步回滾剛寫入的 ChromaDB 向量
            try:
                self.dense.collection.delete(ids=ids)
            except Exception:
                pass
            return "Failed to update BM25, rolled back vector DB."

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
        self,
        message: str,
        topK: int = 5,
        rerank_pool: int = 15,
        sources: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        # 1. 粗召回階段：BM25 與 E5 各抓 candidate_k 筆（若指定 sources 則於此層直接過濾）
        candidate_k = max(rerank_pool, topK * 3)

        relevant_chunks_sparse, source_sparse = self.sparse.retrieve(
            query=message, topK=candidate_k, sources=sources
        )
        relevant_chunks_dense, source_dense = self.dense.retrieve(
            query=message, topK=candidate_k, sources=sources
        )

        fused_chunks, fused_sources = self._reciprocal_rank_fusion(
            [
                (relevant_chunks_sparse, source_sparse),
                (relevant_chunks_dense, source_dense),
            ]
        )

        # 依 (source, article) 去重，避免重複的 Part 佔用 Rerank 與 Top-K 名額
        dedup_chunks: List[str] = []
        dedup_sources: List[Dict[str, Any]] = []
        seen_keys = set()

        for chunk, meta in zip(fused_chunks, fused_sources):
            key = (meta.get("source", ""), meta.get("article", ""))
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

    def delete_document(self, filename: str) -> Dict[str, Any]:
        """四層同步刪除指定文件：ChromaDB、BM25、raw_files + parsed_md、page_images"""
        stem = Path(filename).stem
        errors = []

        # 1. 刪除 ChromaDB 向量
        dense_deleted = 0
        try:
            dense_deleted = self.dense.delete_by_source(filename)
        except Exception as e:
            errors.append(f"VectorDB delete error: {e}")

        # 2. 刪除 BM25 索引並重建
        sparse_deleted = 0
        try:
            sparse_deleted = self.sparse.delete_by_source(filename)
        except Exception as e:
            errors.append(f"SparseDB delete error: {e}")

        # 3. 刪除永久原始檔與最終 .md 檔
        removed_files = []
        raw_path = RAW_FILES_DIR / filename
        md_path = PARSED_MD_DIR / f"{stem}.md"

        for target_path in [raw_path, md_path]:
            try:
                if target_path.exists():
                    target_path.unlink()
                    removed_files.append(target_path.name)
            except Exception as e:
                errors.append(f"File delete error ({target_path.name}): {e}")

        # 4. 刪除對應的流程圖雙圖資料夾
        img_dir = get_page_image_dir(stem)
        removed_image_dir = False
        try:
            if img_dir.exists() and img_dir.is_dir():
                shutil.rmtree(img_dir)
                removed_image_dir = True
        except Exception as e:
            errors.append(f"Image dir delete error ({img_dir.name}): {e}")

        return {
            "success": len(errors) == 0,
            "filename": filename,
            "deleted_chunks": max(dense_deleted, sparse_deleted),
            "removed_files": removed_files,
            "removed_image_dir": removed_image_dir,
            "errors": errors,
        }

    def clear(self, clear_files: bool = True) -> str:
        errors = []

        # 1. 無條件清空並重建 ChromaDB 向量資料庫（不依賴原始檔、md 或圖片是否存在）
        try:
            collection_name = getattr(self.dense.collection, "name", "4rag")
            existing_names = [
                c.name if hasattr(c, "name") else str(c)
                for c in self.dense.client.list_collections()
            ]
            if collection_name in existing_names:
                self.dense.client.delete_collection(name=collection_name)

            self.dense.collection = self.dense.client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.dense.embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            print("[VectorDB] Collection cleared and re-created successfully.")
        except Exception as e:
            errors.append(f"VectorDB clear error: {e}")

        # 2. 無條件清空記憶體與磁碟上的稀疏檢索（BM25）索引
        try:
            self.sparse._chunks = []
            self.sparse._metadatas = []
            self.sparse._bm25 = None

            for p in [BM25_PATH, CORPUS_PATH, METADATA_PATH, LEGACY_METADATA_PATH]:
                if p.exists():
                    p.unlink(missing_ok=True)

            print("[SparseDB] BM25 index and corpus files deleted successfully.")
        except Exception as e:
            errors.append(f"SparseDB clear error: {e}")

        # 3. 若指定清理實體檔案，僅在目錄存在時清理（不存在時直接略過，絕不報錯）
        if clear_files:
            for target_dir in [RAW_FILES_DIR, PARSED_MD_DIR, PAGE_IMAGES_DIR]:
                try:
                    if target_dir.exists() and target_dir.is_dir():
                        shutil.rmtree(target_dir)
                    target_dir.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    errors.append(f"Directory clear error ({target_dir.name}): {e}")

        if errors:
            return f"Clear completed with errors: {'; '.join(errors)}"
        return "Success. VectorDB and SparseDB have been completely cleared."