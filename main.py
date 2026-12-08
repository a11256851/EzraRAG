from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
import time
from typing import List

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
import uvicorn

from src.agent import (
    LangChainAgentManager,
    Parser,
    Plain_text_chunker,
    RetrievalManager,
    School_rules_chunker,
)

current_file = Path(__file__).resolve()
tmp_dir = current_file.parent / "tmp"
md_output_dir = tmp_dir / "md"
md_output_dir.mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent_manager = LangChainAgentManager()
    app.state.agent_manager.warmup()

    app.state.retrieval_manager = RetrievalManager()
    app.state.parser = Parser()
    app.state.plain_chunker = Plain_text_chunker()
    app.state.pdf_chunker = School_rules_chunker()

    app.state.parser.warmup()

    yield

    temp_dir = Path("tmp")
    if temp_dir.exists():
        try:
            shutil.rmtree(temp_dir)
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


@app.get("/editor")
async def get_editor_ui():
    return FileResponse("pages/editor.html")


@app.post("/api/store")
async def store(request: Request, files: List[UploadFile] = File(...)):
    retrieval_manager = request.app.state.retrieval_manager
    plain_chunker = request.app.state.plain_chunker
    parser = request.app.state.parser

    temp_dir = Path("tmp")
    temp_dir.mkdir(exist_ok=True)

    wrapped_files = []
    needed2parse = []
    success_count = 0

    class CompatibleFile:
        def __init__(self, path):
            self.name = str(path)

    try:
        for file in files:
            file_ext = Path(file.filename).suffix.lower().lstrip(".")
            temp_file_path = temp_dir / file.filename
            with open(temp_file_path, "wb") as f:
                f.write(await file.read())
            if file_ext == "pdf":
                needed2parse.append(CompatibleFile(temp_file_path))
            else:
                wrapped_files.append(CompatibleFile(temp_file_path))

        for file in wrapped_files:
            filename = Path(file.name).name
            file_path = file.name

            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    file_text = f.read()

                plain_metadata, plain_chunks = plain_chunker.chunk(
                    file_text, filename=filename
                )
                chunks = [chunk["content"] for chunk in plain_chunks]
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
                if chunks:
                    msg = retrieval_manager.store(chunks=chunks, metadata=metadata)
                    if "Success" in msg:
                        success_count += 1
            except Exception as e:
                print(f"Failed to read {filename}: {e}")

        if needed2parse:
            parsed_raw_contents = parser.parse(files=needed2parse, contexts={})
            for file_obj, content in zip(needed2parse, parsed_raw_contents):
                pdf_filename = Path(file_obj.name).name
                temp_md_path = md_output_dir / f"temp_{Path(pdf_filename).stem}.md"
                with open(temp_md_path, "w", encoding="utf-8") as f:
                    f.write(content)
                time.sleep(0.1)
                with open(temp_md_path, "r", encoding="utf-8") as f:
                    MDcontent = f.read()

                pdf_metadata, pdf_chunks = plain_chunker.chunk(
                    MDcontent, filename=pdf_filename
                )

                chunks = [chunk["content"] for chunk in pdf_chunks]
                # 【關鍵串接】將 Chunker 提取的雙圖永久路徑寫入資料庫 metadata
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

                if chunks:
                    msg = retrieval_manager.store(chunks=chunks, metadata=metadata)
                    if "Success" in msg:
                        success_count += 1

        total_files = len(wrapped_files) + len(needed2parse)

    except Exception as e:
        return {"status": "error", "message": str(e)}

    finally:
        for f_list in [wrapped_files, needed2parse]:
            for f in f_list:
                try:
                    if os.path.exists(f.name):
                        os.remove(f.name)
                except Exception as ce:
                    print(f"[Warning] Failed to remove temp file {f.name}: {ce}")

    return {
        "status": "success" if success_count > 0 else "failed",
        "message": f"Successfully processed {success_count}/{total_files} files.",
    }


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
):
    agent_manager = request.app.state.agent_manager
    retrieval_manager = request.app.state.retrieval_manager

    USER_PROMPT = """
    Relevant Content:
    {context}

    User Question:
    {question}
    """.strip()

    sources = []
    try:
        relevant_chunks, sources = retrieval_manager.retrieve(message=question, topK=5)
        context = "\n\n".join(relevant_chunks)
    except Exception as e:
        context = f"Failed to Retrieve: {e}"

    # 【動態調圖與 GTX 1080 Ti 顯存保護】鎖定單一主力頁碼，避免跨頁圖片干擾
    selected_full_images: List[str] = []
    selected_crop_images: List[str] = []
    MAX_FULL_IMAGES = 1
    MAX_CROP_IMAGES = 2

    target_page = ""
    # 1. 優先比對問題中是否明確提及某個 Chunk 的 stage
    for meta in sources:
        if not isinstance(meta, dict):
            continue
        stage = meta.get("stage", "").strip()
        pages = meta.get("pages", "").split("|")[0].strip()
        if stage and pages and meta.get("full_images"):
            clean_stage = stage.replace("過程活動-", "").strip()
            if clean_stage and clean_stage in question:
                target_page = pages
                break

    # 2. 若無 stage 直接命中，改用排名加權投票選出主力頁碼
    if not target_page:
        page_scores: dict[str, int] = {}
        weights = [3, 2, 1, 1, 1]
        for idx, meta in enumerate(sources):
            if not isinstance(meta, dict) or not meta.get("full_images"):
                continue
            pages = [p.strip() for p in meta.get("pages", "").split("|") if p.strip()]
            w = weights[idx] if idx < len(weights) else 1
            for p in pages:
                page_scores[p] = page_scores.get(p, 0) + w
        if page_scores:
            target_page = max(page_scores, key=page_scores.get)

    # 3. 僅收集屬於 target_page 的整頁圖與局部細節圖
    if target_page:
        for meta in sources:
            if not isinstance(meta, dict):
                continue
            pages_in_meta = [p.strip() for p in meta.get("pages", "").split("|") if p.strip()]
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


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=9000, reload=True)
