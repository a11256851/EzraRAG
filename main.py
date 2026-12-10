import builtins
import io
import sys


class _SafeTextStream(io.TextIOBase):
    """包裝 stdout/stderr，防止 Windows 子進程管線斷開或 handle 無效時拋出 Errno 22"""

    def __init__(self, stream):
        self._stream = stream

    def write(self, s):
        if self._stream is None:
            return len(s)
        try:
            return self._stream.write(s)
        except OSError:
            return len(s)

    def flush(self):
        if self._stream is None:
            return
        try:
            self._stream.flush()
        except OSError:
            pass

    def isatty(self):
        return False


sys.stdout = _SafeTextStream(sys.stdout)
sys.stderr = _SafeTextStream(sys.stderr)

_orig_print = builtins.print


def _safe_print(*args, **kwargs):
    try:
        _orig_print(*args, **kwargs)
    except OSError:
        pass


builtins.print = _safe_print

import asyncio
import json
import os
import shutil
import socket
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, unquote

import uvicorn
from fastapi import Body, FastAPI, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from src.agent import (
    LangChainAgentManager,
    Parser,
    Plain_text_chunker,
    RetrievalManager,
    School_rules_chunker,
)
from src.agent.parser import get_page_image_dir
from src.agent.storage import PARSED_MD_DIR, RAW_FILES_DIR

current_file = Path(__file__).resolve()
tmp_dir = current_file.parent / "tmp"
md_output_dir = tmp_dir / "md"
tmp_dir.mkdir(parents=True, exist_ok=True)
md_output_dir.mkdir(parents=True, exist_ok=True)
RAW_FILES_DIR.mkdir(parents=True, exist_ok=True)
PARSED_MD_DIR.mkdir(parents=True, exist_ok=True)

TMP_MAX_AGE_SECONDS = 24 * 60 * 60  # 24 小時（86400 秒）
TMP_CLEANUP_INTERVAL_SECONDS = 60 * 60  # 每 1 小時檢查一次


def purge_expired_tmp_files(
    base_tmp_dir: Path, max_age_seconds: int = TMP_MAX_AGE_SECONDS
) -> int:
    """掃描並刪除 tmp 目錄內超過指定秒數的檔案，並清理空的子目錄"""
    if not base_tmp_dir.exists():
        return 0

    now = time.time()
    deleted_count = 0

    # 1. 刪除超過 24 小時的檔案
    for item in base_tmp_dir.rglob("*"):
        if item.is_file():
            try:
                file_age = now - item.stat().st_mtime
                if file_age >= max_age_seconds:
                    item.unlink(missing_ok=True)
                    deleted_count += 1
            except Exception as e:
                print(f"[Warning][TmpCleanup] Failed to remove {item}: {e}")

    # 2. 由深到淺移除已無檔案的空子資料夾（保留 tmp 與 tmp/md 根目錄）
    protected_dirs = {base_tmp_dir.resolve(), md_output_dir.resolve()}
    for subdir in sorted(
        (p for p in base_tmp_dir.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        if subdir.resolve() in protected_dirs:
            continue
        try:
            if not any(subdir.iterdir()):
                subdir.rmdir()
        except Exception:
            pass

    if deleted_count > 0:
        print(
            f"[TmpCleanup] Automatically deleted {deleted_count} expired file(s) (>24h) in '{base_tmp_dir}'."
        )
    return deleted_count


async def periodic_tmp_cleanup_worker():
    """背景定時清理協程：啟動時先巡檢一次，之後每小時巡檢一次"""
    while True:
        try:
            await asyncio.to_thread(
                purge_expired_tmp_files, tmp_dir, TMP_MAX_AGE_SECONDS
            )
        except Exception as e:
            print(f"[Warning][TmpCleanup] Unexpected error during cleanup: {e}")
        await asyncio.sleep(TMP_CLEANUP_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent_manager = LangChainAgentManager()
    app.state.agent_manager.warmup()

    app.state.retrieval_manager = RetrievalManager()
    app.state.parser = Parser()
    app.state.plain_chunker = Plain_text_chunker()
    app.state.pdf_chunker = School_rules_chunker()

    app.state.parser.warmup()

    # 啟動 tmp 24 小時自動清理背景任務
    cleanup_task = asyncio.create_task(periodic_tmp_cleanup_worker())

    yield

    # 關閉前先停止定時清理任務
    cleanup_task.cancel()
    with suppress(asyncio.CancelledError):
        await cleanup_task

    if tmp_dir.exists():
        try:
            shutil.rmtree(tmp_dir)
            print("[Shutdown] Successfully cleared temporary upload directory.")
        except Exception as e:
            print(f"[Warning][Shutdown] Failed to clear temp directory: {e}")

    try:
        if hasattr(app.state.retrieval_manager, "dense") and hasattr(
            app.state.retrieval_manager.dense, "client"
        ):
            if hasattr(app.state.retrieval_manager.dense.client, "close"):
                app.state.retrieval_manager.dense.client.close()
                print("[Shutdown] ChromaDB client closed successfully.")
    except Exception as e:
        print(f"[Warning][Shutdown] Error closing ChromaDB client: {e}")
    print("[Shutdown] Closed.")


app = FastAPI(title="LangChain Agent Web UI", lifespan=lifespan)


@app.get("/")
async def get_web_ui():
    return FileResponse("pages/index.html")


"""保留功能，但暫時不使用"""


@app.get("/editor")
async def get_editor_ui():
    return FileResponse("pages/editor.html")


@app.get("/file_Management")
async def get_file_management_ui():
    return FileResponse("pages/file_Management.html")


@app.post("/api/store")
async def store(request: Request, files: List[UploadFile] = File(...)):
    retrieval_manager: RetrievalManager = request.app.state.retrieval_manager
    plain_chunker: Plain_text_chunker = request.app.state.plain_chunker
    parser: Parser = request.app.state.parser

    tmp_dir.mkdir(parents=True, exist_ok=True)
    md_output_dir.mkdir(parents=True, exist_ok=True)
    RAW_FILES_DIR.mkdir(parents=True, exist_ok=True)
    PARSED_MD_DIR.mkdir(parents=True, exist_ok=True)

    wrapped_files = []
    needed2parse = []
    file_results: List[Dict[str, Any]] = []
    seen_batch_filenames = set()

    class CompatibleFile:
        def __init__(self, path):
            self.name = str(path)

    def _rollback_file_artifacts(target_filename: str):
        try:
            retrieval_manager.delete_document(target_filename)
        except Exception as rb_err:
            print(f"[Warning] Rollback failed for {target_filename}: {rb_err}")

    try:
        # 1. 前置重複檢查（零寫入攔截）
        for file in files:
            safe_filename = Path(file.filename or "").name
            if not safe_filename:
                file_results.append(
                    {
                        "filename": str(file.filename),
                        "status": "error",
                        "message": "無效的檔案名稱。",
                        "chunks_count": 0,
                    }
                )
                continue

            if (
                safe_filename in seen_batch_filenames
                or retrieval_manager.document_exists(safe_filename)
            ):
                file_results.append(
                    {
                        "filename": safe_filename,
                        "status": "duplicate",
                        "message": f"檔案 '{safe_filename}' 已存在，請先刪除舊文件或更改檔名後再上傳。",
                        "chunks_count": 0,
                    }
                )
                continue

            seen_batch_filenames.add(safe_filename)
            file_ext = Path(safe_filename).suffix.lower().lstrip(".")
            temp_file_path = tmp_dir / safe_filename
            with open(temp_file_path, "wb") as f:
                f.write(await file.read())

            if file_ext == "pdf":
                needed2parse.append(CompatibleFile(temp_file_path))
            else:
                wrapped_files.append(CompatibleFile(temp_file_path))

        # 2. 處理純文字 / Markdown 檔案
        for file in wrapped_files:
            filename = Path(file.name).name
            stem = Path(filename).stem
            file_path = Path(file.name)

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    file_text = f.read()

                plain_metadata, plain_chunks = plain_chunker.chunk(
                    file_text, filename=filename
                )
                chunks = [chunk["content"] for chunk in plain_chunks]
                if not chunks:
                    file_results.append(
                        {
                            "filename": filename,
                            "status": "error",
                            "message": "無法從檔案中提取有效文字內容。",
                            "chunks_count": 0,
                        }
                    )
                    continue

                metadata = [
                    {
                        "source": plain_metadata["title"],
                        "article": chunk["article"],
                        "stage": chunk.get("stage", ""),
                        "pages": chunk.get("pages", ""),
                        "full_images": chunk.get("full_images", ""),
                        "crop_images": chunk.get("crop_images", ""),
                    }
                    for chunk in plain_chunks
                ]

                shutil.copy2(file_path, RAW_FILES_DIR / filename)
                (PARSED_MD_DIR / f"{stem}.md").write_text(file_text, encoding="utf-8")

                msg = retrieval_manager.store(chunks=chunks, metadata=metadata)
                if "Success" in msg:
                    file_results.append(
                        {
                            "filename": filename,
                            "status": "success",
                            "message": f"文件儲存與索引建立完成（共 {len(chunks)} 個段落）。",
                            "chunks_count": len(chunks),
                        }
                    )
                else:
                    _rollback_file_artifacts(filename)
                    file_results.append(
                        {
                            "filename": filename,
                            "status": "error",
                            "message": f"資料庫寫入失敗：{msg}",
                            "chunks_count": 0,
                        }
                    )
            except Exception as e:
                _rollback_file_artifacts(filename)
                file_results.append(
                    {
                        "filename": filename,
                        "status": "error",
                        "message": f"處理檔案時發生錯誤：{e}",
                        "chunks_count": 0,
                    }
                )

        # 3. 處理 PDF 檔案
        for file_obj in needed2parse:
            pdf_temp_path = Path(file_obj.name)
            pdf_filename = pdf_temp_path.name
            stem = pdf_temp_path.stem

            try:
                parsed_raw_contents = parser.parse(files=[file_obj], contexts={})
                if (
                    not parsed_raw_contents
                    or isinstance(parsed_raw_contents, str)
                    or parsed_raw_contents[0].startswith("Failed to read ")
                ):
                    err_detail = (
                        parsed_raw_contents[0]
                        if isinstance(parsed_raw_contents, list) and parsed_raw_contents
                        else str(parsed_raw_contents)
                    )
                    _rollback_file_artifacts(pdf_filename)
                    file_results.append(
                        {
                            "filename": pdf_filename,
                            "status": "error",
                            "message": f"PDF 解析失敗：{err_detail}",
                            "chunks_count": 0,
                        }
                    )
                    continue

                content = parsed_raw_contents[0]
                temp_md_path = md_output_dir / f"temp_{stem}.md"
                with open(temp_md_path, "w", encoding="utf-8") as f:
                    f.write(content)
                time.sleep(0.05)
                with open(temp_md_path, "r", encoding="utf-8") as f:
                    MDcontent = f.read()

                pdf_metadata, pdf_chunks = plain_chunker.chunk(
                    MDcontent, filename=pdf_filename
                )
                chunks = [chunk["content"] for chunk in pdf_chunks]
                if not chunks:
                    _rollback_file_artifacts(pdf_filename)
                    file_results.append(
                        {
                            "filename": pdf_filename,
                            "status": "error",
                            "message": "PDF 解析完成但無法提取有效文字段落。",
                            "chunks_count": 0,
                        }
                    )
                    continue

                metadata = [
                    {
                        "source": pdf_metadata["title"],
                        "article": chunk["article"],
                        "stage": chunk.get("stage", ""),
                        "pages": chunk.get("pages", ""),
                        "full_images": chunk.get("full_images", ""),
                        "crop_images": chunk.get("crop_images", ""),
                    }
                    for chunk in pdf_chunks
                ]

                shutil.copy2(pdf_temp_path, RAW_FILES_DIR / pdf_filename)
                (PARSED_MD_DIR / f"{stem}.md").write_text(MDcontent, encoding="utf-8")

                msg = retrieval_manager.store(chunks=chunks, metadata=metadata)
                if "Success" in msg:
                    file_results.append(
                        {
                            "filename": pdf_filename,
                            "status": "success",
                            "message": f"PDF 解析、永久儲存與索引建立完成（共 {len(chunks)} 個段落）。",
                            "chunks_count": len(chunks),
                        }
                    )
                else:
                    _rollback_file_artifacts(pdf_filename)
                    file_results.append(
                        {
                            "filename": pdf_filename,
                            "status": "error",
                            "message": f"資料庫寫入失敗：{msg}",
                            "chunks_count": 0,
                        }
                    )
            except Exception as e:
                _rollback_file_artifacts(pdf_filename)
                file_results.append(
                    {
                        "filename": pdf_filename,
                        "status": "error",
                        "message": f"處理 PDF 時發生錯誤：{e}",
                        "chunks_count": 0,
                    }
                )

        total_files = len(files)
        success_count = sum(1 for r in file_results if r["status"] == "success")

        if success_count == total_files and total_files > 0:
            overall_status = "success"
        elif success_count > 0:
            overall_status = "partial_success"
        else:
            overall_status = "failed"

        return {
            "status": overall_status,
            "message": f"Successfully processed {success_count}/{total_files} files.",
            "results": file_results,
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "results": file_results,
        }

    finally:
        for f_list in [wrapped_files, needed2parse]:
            for f in f_list:
                try:
                    if os.path.exists(f.name):
                        os.remove(f.name)
                except Exception as ce:
                    print(f"[Warning] Failed to remove temp file {f.name}: {ce}")


@app.get("/api/documents")
async def get_documents(
    filename: Optional[str] = Query(
        None, description="指定完整檔名以查詢單一文件詳情、最終 Markdown 與截取圖片清單"
    ),
    keyword: Optional[str] = Query(
        None, description="依關鍵字篩選檔名清單（不分大小寫）"
    ),
):
    """
    統一文件列表與查詢端點：
    - 未帶參數：列出所有已儲存文件（filename, raw_file_size_kb, updated_at）
    - 帶入 keyword：篩選檔名包含關鍵字的文件清單
    - 帶入 filename：回傳該文件的詳細資訊、md_content、raw_url 與截取圖片清單（images）
    """
    try:
        RAW_FILES_DIR.mkdir(parents=True, exist_ok=True)
        PARSED_MD_DIR.mkdir(parents=True, exist_ok=True)

        # 模式 C：指定 filename 精準查詢單一文件詳情、.md 內容與圖片清單
        if filename is not None and filename.strip():
            safe_filename = Path(unquote(filename)).name
            stem = Path(safe_filename).stem
            raw_path = RAW_FILES_DIR / safe_filename
            md_path = PARSED_MD_DIR / f"{stem}.md"

            if not raw_path.exists() and not md_path.exists():
                return JSONResponse(
                    status_code=404,
                    content={
                        "status": "not_found",
                        "message": f"找不到指定文件：'{safe_filename}'",
                    },
                )

            ref_path = raw_path if raw_path.exists() else md_path
            stat = ref_path.stat()
            size_kb = (
                round(raw_path.stat().st_size / 1024, 1) if raw_path.exists() else 0.0
            )
            updated_at = datetime.fromtimestamp(stat.st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            md_content = md_path.read_text(encoding="utf-8") if md_path.exists() else ""

            # 掃描該文件於 page_images/ 下截取的所有整頁圖與局部裁切圖
            images_list: List[Dict[str, str]] = []
            img_dir = get_page_image_dir(stem)
            encoded_doc = quote(safe_filename, safe="")
            if img_dir.exists() and img_dir.is_dir():
                for img_file in sorted(img_dir.glob("*.png")):
                    img_name = img_file.name
                    img_type = "full" if "_full" in img_name else "crop"
                    images_list.append(
                        {
                            "name": img_name,
                            "type": img_type,
                            "url": f"/api/documents/{encoded_doc}/images/{quote(img_name, safe='')}",
                        }
                    )

            return {
                "status": "success",
                "document": {
                    "filename": safe_filename,
                    "raw_file_size_kb": size_kb,
                    "updated_at": updated_at,
                    "has_raw_file": raw_path.exists(),
                    "raw_url": (
                        f"/api/documents/{encoded_doc}/raw" if raw_path.exists() else ""
                    ),
                    "md_content": md_content,
                    "images": images_list,
                },
            }

        # 模式 A / B：列出全部文件或依 keyword 篩選
        kw = keyword.strip().lower() if keyword else ""
        documents = []

        for file_path in sorted(
            RAW_FILES_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            if not file_path.is_file():
                continue
            if kw and kw not in file_path.name.lower():
                continue

            stat = file_path.stat()
            documents.append(
                {
                    "filename": file_path.name,
                    "raw_file_size_kb": round(stat.st_size / 1024, 1),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                }
            )

        return {
            "status": "success",
            "total_documents": len(documents),
            "documents": documents,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/documents/{filename}/raw")
async def get_raw_document_file(filename: str):
    """直接回傳永久保存的原始檔案（供網頁內嵌預覽或新分頁開啟）"""
    safe_filename = Path(unquote(filename)).name
    raw_path = RAW_FILES_DIR / safe_filename

    if not safe_filename or not raw_path.exists() or not raw_path.is_file():
        return JSONResponse(
            status_code=404,
            content={
                "status": "not_found",
                "message": f"找不到原始檔案：'{safe_filename}'",
            },
        )

    ext = raw_path.suffix.lower()
    if ext == ".pdf":
        media_type = "application/pdf"
    elif ext in {".txt", ".md", ".csv", ".json"}:
        media_type = "text/plain; charset=utf-8"
    else:
        media_type = "application/octet-stream"

    # 設定 inline 讓瀏覽器優先在頁面內預覽而非強制觸發下載
    encoded_name = quote(safe_filename)
    headers = {"Content-Disposition": f"inline; filename*=UTF-8''{encoded_name}"}
    return FileResponse(path=str(raw_path), media_type=media_type, headers=headers)


@app.get("/api/documents/{filename}/images/{image_name}")
async def get_document_extracted_image(filename: str, image_name: str):
    """回傳指定文件解析時截取的整頁圖或局部裁切圖"""
    safe_filename = Path(unquote(filename)).name
    safe_image_name = Path(unquote(image_name)).name
    if not safe_filename or not safe_image_name:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "無效的檔案或圖片名稱。"},
        )

    stem = Path(safe_filename).stem
    img_dir = get_page_image_dir(stem).resolve()
    target_img = (img_dir / safe_image_name).resolve()

    # 確保目標路徑嚴格位於該文件的圖片資料夾內
    if (
        img_dir not in target_img.parents
        or not target_img.exists()
        or not target_img.is_file()
    ):
        return JSONResponse(
            status_code=404,
            content={
                "status": "not_found",
                "message": f"找不到圖片：'{safe_image_name}'",
            },
        )

    return FileResponse(path=str(target_img), media_type="image/png")


def _execute_delete_document(
    retrieval_manager: RetrievalManager, filename: str
) -> JSONResponse:
    safe_filename = Path(unquote(filename)).name
    if not safe_filename:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "message": "請提供有效的檔案名稱。"},
        )

    if not retrieval_manager.document_exists(safe_filename):
        return JSONResponse(
            status_code=404,
            content={
                "status": "not_found",
                "message": f"找不到指定文件：'{safe_filename}'",
            },
        )

    result = retrieval_manager.delete_document(safe_filename)
    if result["success"]:
        return JSONResponse(
            status_code=200,
            content={
                "status": "success",
                "message": f"已完整刪除文件 '{safe_filename}' 及其索引與相關檔案。",
                "detail": result,
            },
        )
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "message": f"刪除文件 '{safe_filename}' 時發生部分錯誤：{'; '.join(result['errors'])}",
            "detail": result,
        },
    )


@app.delete("/api/documents/{filename}")
async def delete_document_by_path(request: Request, filename: str):
    """RESTful 刪除指定文件（同時清理 ChromaDB、BM25、原始檔、.md 與流程圖目錄）"""
    retrieval_manager: RetrievalManager = request.app.state.retrieval_manager
    return _execute_delete_document(retrieval_manager, filename)


@app.post("/api/delete")
async def delete_document_by_body(
    request: Request, payload: Dict[str, str] = Body(...)
):
    """相容 POST JSON 格式（{"filename": "..."}）刪除指定文件"""
    retrieval_manager: RetrievalManager = request.app.state.retrieval_manager
    filename = payload.get("filename", "")
    return _execute_delete_document(retrieval_manager, filename)


@app.post("/api/clear")
async def clear_database(request: Request):
    retrieval_manager = request.app.state.retrieval_manager
    try:
        result_message = retrieval_manager.clear()
        if "Success" in result_message:
            return {"status": "success", "message": result_message}
        else:
            return {"status": "failed", "message": result_message}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/chat")
async def chat_stream(
    request: Request,
    question: str = Query(..., description="使用者輸入的問題"),
    thread_id: str = Query("default-thread", description="交談的 Thread ID"),
    sources: Optional[List[str]] = Query(
        None,
        description="指定要檢索的文件檔名清單（可多選，如 ?sources=a.pdf&sources=b.pdf）；不傳則檢索全部文件",
    ),
):
    agent_manager = request.app.state.agent_manager
    retrieval_manager: RetrievalManager = request.app.state.retrieval_manager

    USER_PROMPT = """
    Relevant Content:
    {context}

    User Question:
    {question}
    """.strip()

    target_sources: Optional[List[str]] = None
    missing_sources: List[str] = []

    if sources:
        cleaned = [Path(unquote(s)).name for s in sources if s and s.strip()]
        if cleaned:
            target_sources = cleaned
            missing_sources = [
                s for s in target_sources if not retrieval_manager.document_exists(s)
            ]

    retrieved_sources = []
    if target_sources is not None and len(missing_sources) == len(target_sources):
        context = f"Failed to Retrieve: 指定的文件不存在或尚未建立索引（{', '.join(missing_sources)}）。"
    else:
        try:
            relevant_chunks, retrieved_sources = retrieval_manager.retrieve(
                message=question, topK=5, sources=target_sources
            )
            context = "\n\n".join(relevant_chunks)
        except Exception as e:
            context = f"Failed to Retrieve: {e}"

    selected_full_images: List[str] = []
    selected_crop_images: List[str] = []
    MAX_FULL_IMAGES = 1
    MAX_CROP_IMAGES = 2

    target_page = ""
    for meta in retrieved_sources:
        if not isinstance(meta, dict):
            continue
        stage = meta.get("stage", "").strip()
        pages = meta.get("pages", "").split("|")[0].strip()
        if stage and pages and meta.get("full_images"):
            clean_stage = stage.replace("過程活動-", "").strip()
            if clean_stage and clean_stage in question:
                target_page = pages
                break

    if not target_page:
        page_scores: dict[str, int] = {}
        weights = [3, 2, 1, 1, 1]
        for idx, meta in enumerate(retrieved_sources):
            if not isinstance(meta, dict) or not meta.get("full_images"):
                continue
            pages = [p.strip() for p in meta.get("pages", "").split("|") if p.strip()]
            w = weights[idx] if idx < len(weights) else 1
            for p in pages:
                page_scores[p] = page_scores.get(p, 0) + w
        if page_scores:
            target_page = max(page_scores, key=page_scores.get)

    if target_page:
        for meta in retrieved_sources:
            if not isinstance(meta, dict):
                continue
            pages_in_meta = [
                p.strip() for p in meta.get("pages", "").split("|") if p.strip()
            ]
            if target_page not in pages_in_meta:
                continue

            full_str = meta.get("full_images", "")
            if full_str:
                for p in full_str.split("|"):
                    if p and Path(p).exists() and p not in selected_full_images:
                        if len(selected_full_images) < MAX_FULL_IMAGES:
                            selected_full_images.append(p)

            crop_str = meta.get("crop_images", "")
            if crop_str:
                for p in crop_str.split("|"):
                    if p and Path(p).exists() and p not in selected_crop_images:
                        if len(selected_crop_images) < MAX_CROP_IMAGES:
                            selected_crop_images.append(p)

    has_visual_context = bool(selected_full_images or selected_crop_images)
    if has_visual_context:
        print(
            f"[Chat VLM] Triggered multimodal QA (Page {target_page}) | Full: {selected_full_images} | Crops: {selected_crop_images}"
        )

    async def combined_generator():
        if context.strip():
            yield f"[SEARCH_RESULTS]\n{context}\n|||CONTEXT_SPLITTER|||"
        else:
            yield "[SEARCH_RESULTS]\nNo relevant chunks retrieved.\n|||CONTEXT_SPLITTER|||"

        if has_visual_context:
            async for chunk in agent_manager.get_multimodal_stream_response(
                question=question,
                context=context,
                full_images=selected_full_images,
                crop_images=selected_crop_images,
                thread_id=thread_id,
            ):
                yield chunk
        else:
            async for chunk in agent_manager.get_stream_response(
                USER_PROMPT.format(context=context, question=question), thread_id
            ):
                yield chunk

    return StreamingResponse(combined_generator(), media_type="text/plain")


def _load_server_network_config() -> tuple[list[str], int]:
    config_file = Path(__file__).resolve().parent / "config.json"
    default_ips = ["127.0.0.1"]
    default_port = 9000

    if not config_file.exists():
        return default_ips, default_port

    try:
        data = json.loads(config_file.read_text(encoding="utf-8"))
        raw_ips = data.get("server_ips", default_ips)
        ips: list[str] = []
        if isinstance(raw_ips, list):
            for item in raw_ips:
                val = str(item).strip()
                if not val:
                    continue
                # 正規化 localhost 為 127.0.0.1 並去除重複項目，避免重複綁定同一連接埠
                if val.lower() == "localhost":
                    val = "127.0.0.1"
                if val not in ips:
                    ips.append(val)
        if not ips:
            ips = default_ips

        port = int(data.get("server_port", default_port))
        if not (1024 <= port <= 65535):
            port = default_port

        return ips, port
    except Exception as e:
        print(f"[Warning] Failed to read network config from config.json: {e}")
        return default_ips, default_port


async def _serve_multi_ips(ips: list[str], port: int):
    # 若包含 0.0.0.0 則直接監聽所有 IPv4 網卡，避免與特定 IPv4 位址重複綁定衝突
    bind_ips = ["0.0.0.0"] if "0.0.0.0" in ips else ips
    sockets = []
    bound_urls = []
    active_ips = []

    for ip in bind_ips:
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((ip, port))
            sock.set_inheritable(True)
            sockets.append(sock)
            active_ips.append(ip)

            display_host = f"[{ip}]" if ":" in ip else ip
            bound_urls.append(f"http://{display_host}:{port}")
        except OSError as e:
            sock.close()
            print(
                f"[Warning][Server] 無法綁定 IP {ip}:{port}（該網卡可能未連線或非本機 IP，已自動略過）：{e}"
            )

    if not sockets:
        raise RuntimeError(
            f"設定的所有 IP ({', '.join(bind_ips)}) 皆無法在 Port {port} 綁定，請檢查網路狀態或設定檔。"
        )

    print(f"[Server] Listening on active endpoints: {', '.join(bound_urls)}")

    config = uvicorn.Config("main:app", host=active_ips[0], port=port, reload=False)
    server = uvicorn.Server(config)
    try:
        await server.serve(sockets=sockets)
    finally:
        for sock in sockets:
            sock.close()


if __name__ == "__main__":
    target_ips, target_port = _load_server_network_config()
    try:
        asyncio.run(_serve_multi_ips(target_ips, target_port))
    except KeyboardInterrupt:
        print("[Server] Received Ctrl+C, exited cleanly.")
