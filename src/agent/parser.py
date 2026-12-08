import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import traceback
from typing import Dict, List
from urllib.parse import unquote
import uuid

from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.pipeline_options import (
    EasyOcrOptions,
    PdfPipelineOptions,
    TableFormerMode,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRef, ImageRefMode, PictureItem, TableItem
import fitz  # PyMuPDF

from .basic_agent import LangChainAgentManager

current_dir = Path(__file__).parent
root_dir = current_dir.parent.parent
tmp_dir = root_dir / "tmp"
# 永久整頁與局部流程圖儲存目錄（重啟伺服器不會被清空）
PAGE_IMAGES_DIR = current_dir / "data" / "page_images"


class Parser:
    def __init__(self, use_gpu: bool = True):
        self.agent = LangChainAgentManager()

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.ocr_options = EasyOcrOptions(
            lang=["ch_tra", "en"],
            use_gpu=use_gpu,
        )
        pipeline_options.do_table_structure = True
        pipeline_options.generate_picture_images = True
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        pipeline_options.images_scale = 4.16

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def warmup(self):
        """在 main.py 啟動時預先載入 Docling 的三個 AI 模型（EasyOCR、TableFormer、Heron）"""
        print("Warming up Docling AI models...")
        try:
            doc = fitz.open()
            page = doc.new_page(width=200, height=200)
            page.draw_rect(fitz.Rect(20, 20, 180, 100))
            page.draw_line(fitz.Point(20, 60), fitz.Point(180, 60))
            page.draw_line(fitz.Point(100, 20), fitz.Point(100, 100))
            page.insert_text((30, 45), "A")
            page.insert_text((110, 45), "B")
            pdf_bytes = doc.tobytes()
            doc.close()

            stream = DocumentStream(name="warmup.pdf", stream=BytesIO(pdf_bytes))
            self.converter.convert(stream)
            print("Docling AI models warmed up successfully.")
        except Exception as e:
            print(f"Failed to warm up Docling models: {e}")

    def _step1_remove_watermarks(self, input_pdf: str, output_pdf: Path) -> Path:
        """
        階段 1：底層移除 PDF 浮水印（絕不使用白色方塊塗白，完整保留所有表格格線與向量流程圖）：
        1. 移除頁面資源中的浮水印 Form XObject / 浮水印圖片物件。
        2. 透過 PyMuPDF Redact（設定 fill=None 透明底色）清除傾斜文字或淺灰色背景浮水印文字。
        """
        output_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc = fitz.open(input_pdf)

        for page in doc:
            # 1. 清除常見的浮水印 XObject（如 Watermark / Artifact 命名或全頁覆蓋透明圖層）
            page_xref = page.xref
            xobjects = doc.xref_get_keys(page_xref)
            if "Resources" in xobjects:
                res_str = doc.xref_get_key(page_xref, "Resources")
                # 掃描頁面引用的 XObject，若名稱包含 Watermark 或 Fm0/WM 等常見浮水印標記則移除引用
                for item in page.get_xobjects():
                    xref, name = item[0], item[1]
                    if any(k in name.lower() for k in ["watermark", "wm", "bg"]):
                        page.delete_image(xref) if hasattr(page, "delete_image") else None

            # 2. 偵測並清除「斜向旋轉文字」或「淺灰色浮水印文字」（絕不蓋白底，fill=None 純粹刪字）
            text_dict = page.get_text("dict")
            watermark_found = False

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:  # 僅處理文字區塊
                    continue
                for line in block.get("lines", []):
                    # 檢查文字方向（dir）：正常水平文字為 (1.0, 0.0)，斜向浮水印兩者皆非 0
                    dir_x, dir_y = line.get("dir", (1.0, 0.0))
                    is_rotated = abs(dir_x) < 0.99 and abs(dir_y) > 0.01

                    for span in line.get("spans", []):
                        color_int = span.get("color", 0)
                        r = (color_int >> 16) & 0xFF
                        g = (color_int >> 8) & 0xFF
                        b = color_int & 0xFF
                        # 判斷是否為淺灰色浮水印文字（RGB 三色皆大於 180，例如 #C0C0C0 / #D3D3D3）
                        is_light_gray = (r > 180 and g > 180 and b > 180) and not (r == 255 and g == 255 and b == 255)

                        if is_rotated or is_light_gray:
                            span_rect = fitz.Rect(span["bbox"])
                            # fill=None 代表完全透明刪除文字指令，不會塗白底下的表格線條或流程圖
                            page.add_redact_annot(span_rect, fill=None)
                            watermark_found = True

            if watermark_found:
                # 僅套用文字刪除，保留所有向量圖形與表格框線（graphics=0, images=0）
                page.apply_redactions(images=0, graphics=0)

        doc.save(str(output_pdf), garbage=4, deflate=True)
        doc.close()
        return output_pdf
    
    def _step2_docling_convert(
        self,
        pdf_path: Path,
        raw_md_path: Path,
        imgs_dir: Path,
        doc_stem: str,
    ) -> tuple[str, List[Dict[str, object]]]:
        """
        階段 2：
        1. 正常執行 Docling save_as_markdown，完整保留所有 PictureItem 與 TableItem 的文件原始閱讀順序。
        2. 依序走訪 result.document.iterate_items()：
           - 有效 PictureItem（排除頁首 Logo 與誤判為圖片的純文字雙語區塊）：原地覆寫為 300 DPI 高畫質裁切圖。
           - 含向量流程圖的 TableItem（雙重鐵證驗證）：在 Markdown 中該表格的原位置插入流程圖標記，確保與一般圖片嚴格按文件順序排列。
        """
        imgs_dir.mkdir(parents=True, exist_ok=True)
        result = self.converter.convert(str(pdf_path))

        # 1. 先讓 Docling 依原書順序安全匯出 Markdown，絕不修改內部 Node 引用避免 Duplicate ref
        result.document.save_as_markdown(
            filename=raw_md_path,
            artifacts_dir=imgs_dir,
            image_mode=ImageRefMode.REFERENCED,
        )
        raw_md_text = raw_md_path.read_text(encoding="utf-8")
        doc = fitz.open(str(pdf_path))

        tables_by_page: Dict[int, list] = {}
        for item, _ in result.document.iterate_items():
            if isinstance(item, TableItem) and getattr(item, "prov", None):
                tables_by_page.setdefault(item.prov[0].page_no, []).append(item)

        def _expand_to_enclosing_table(pic_rect: fitz.Rect, page: fitz.Page, page_no: int) -> fitz.Rect:
            pic_center = fitz.Point(
                (pic_rect.x0 + pic_rect.x1) / 2,
                (pic_rect.y0 + pic_rect.y1) / 2,
            )
            page_height = page.rect.height
            expanded_rect = fitz.Rect(pic_rect)

            for tbl_item in tables_by_page.get(page_no, []):
                t_bbox = tbl_item.prov[0].bbox
                tbl_rect = fitz.Rect(
                    t_bbox.l,
                    page_height - t_bbox.t,
                    t_bbox.r,
                    page_height - t_bbox.b,
                )
                if tbl_rect.contains(pic_center) or expanded_rect.intersects(tbl_rect):
                    expanded_rect |= tbl_rect

            margin = 4.0
            final_rect = fitz.Rect(
                expanded_rect.x0 - margin,
                expanded_rect.y0 - margin,
                expanded_rect.x1 + margin,
                expanded_rect.y1 + margin,
            )
            final_rect.intersect(page.rect)
            return final_rect

        page_vector_cache: Dict[int, tuple[list, list, list]] = {}

        def _get_page_vector_features(page_no: int, page: fitz.Page):
            if page_no in page_vector_cache:
                return page_vector_cache[page_no]

            page_height = page.rect.height
            step_boxes = []
            arrow_diagonals = []

            for d in page.get_drawings():
                r = d["rect"]
                # 排除頁首（頂部 13%）與頁尾（底部 8%）的文件外框/表頭格線
                if r.y1 < page_height * 0.13 or r.y0 > page_height * 0.92:
                    continue
                if d.get("color") is None:
                    continue

                items = d.get("items", [])

                # 不可選取的封閉向量步驟方框（排除極扁的單行欄位格線，限制高 >= 18 且寬 <= 220）
                is_closed = d.get("closePath", False) or any(it[0] == "re" for it in items)
                if is_closed and (30 <= r.width <= 220) and (18 <= r.height <= 85):
                    box_text = page.get_text("text", clip=r).strip()
                    # 排除文件代碼框（DOC-xxx）與純數字編號框，節點通常為 2~35 字的中文或英文短詞
                    if 2 <= len(box_text) <= 35 and not box_text.startswith("DOC-"):
                        step_boxes.append(r)

                # 不可選取的向量箭頭斜線
                for it in items:
                    if it[0] == "l":
                        p1, p2 = it[1], it[2]
                        dx, dy = abs(p1.x - p2.x), abs(p1.y - p2.y)
                        if dx > 2.0 and dy > 2.0 and max(dx, dy) < 55:
                            arrow_diagonals.append(r)
                            break

            img_rects = []
            for img_info in page.get_images(full=True):
                for r in page.get_image_rects(img_info[0]):
                    if not r.is_empty and r.width >= 45 and r.height >= 45 and r.y1 >= page_height * 0.13:
                        img_rects.append(r)

            page_vector_cache[page_no] = (step_boxes, arrow_diagonals, img_rects)
            return page_vector_cache[page_no]

        doc_hash = hashlib.md5(doc_stem.encode("utf-8")).hexdigest()[:8]
        permanent_save_dir = PAGE_IMAGES_DIR / f"{doc_stem}_{doc_hash}"

        full_page_paths: Dict[int, str] = {}
        page_crop_counter: Dict[int, int] = {}
        ordered_visual_meta: List[Dict[str, object]] = []
        captured_rects_by_page: Dict[int, List[fitz.Rect]] = {}

        def _is_already_captured(page_no: int, rect: fitz.Rect) -> bool:
            for existing in captured_rects_by_page.get(page_no, []):
                if existing.contains(rect) or rect.contains(existing) or existing == rect:
                    return True
            return False

        def _save_visual_pair(page_no: int, page: fitz.Page, clip_rect: fitz.Rect, label: str) -> bytes:
            captured_rects_by_page.setdefault(page_no, []).append(clip_rect)
            permanent_save_dir.mkdir(parents=True, exist_ok=True)
            page_crop_counter[page_no] = page_crop_counter.get(page_no, 0) + 1
            crop_idx = page_crop_counter[page_no]

            perm_crop_path = permanent_save_dir / f"page_{page_no:03d}_crop_{crop_idx:02d}.png"
            pix_crop = page.get_pixmap(clip=clip_rect, dpi=300)
            png_bytes = pix_crop.tobytes("png")
            perm_crop_path.write_bytes(png_bytes)

            if page_no not in full_page_paths:
                perm_full_path = permanent_save_dir / f"page_{page_no:03d}_full.png"
                pix_full = page.get_pixmap(dpi=300)
                pix_full.save(str(perm_full_path))
                full_page_paths[page_no] = perm_full_path.as_posix()
                print(f"[Parser] Saved permanent full-page screenshot: {perm_full_path}", flush=True)

            raw_page_text = page.get_text("text").strip()
            ordered_visual_meta.append(
                {
                    "page": page_no,
                    "crop_image": perm_crop_path.as_posix(),
                    "full_image": full_page_paths[page_no],
                    "page_text": raw_page_text,
                }
            )
            print(f"[Parser] Saved permanent {label} crop (order #{len(ordered_visual_meta)}): {perm_crop_path}", flush=True)
            return png_bytes

        # 找出 raw_md_text 中所有既有的圖片標記（依閱讀順序）
        md_img_matches = list(re.finditer(r"!\[(.*?)\]\((.*?)\)", raw_md_text))
        pic_idx = 0
        # 記錄 Markdown 文字替換指令：(start, end, replacement_str)
        md_edits: List[tuple[int, int, str]] = []

        # 找出 raw_md_text 中所有 Markdown 表格區塊（依閱讀順序）
        md_table_matches = list(re.finditer(r"(?:^\|.*\|\s*$\n?)+", raw_md_text, flags=re.MULTILINE))
        tbl_idx = 0

        # =========================================================================
        # 2. 嚴格依照文件閱讀順序（iterate_items）處理每個圖片與表格
        # =========================================================================
        for item, _ in result.document.iterate_items():
            # --- 情況 A：PictureItem ---
            if isinstance(item, PictureItem):
                match = md_img_matches[pic_idx] if pic_idx < len(md_img_matches) else None
                pic_idx += 1

                if not getattr(item, "prov", None):
                    if match:
                        md_edits.append((match.start(), match.end(), ""))
                    continue

                prov = item.prov[0]
                page_no = prov.page_no
                page = doc[page_no - 1]
                page_height = page.rect.height
                bbox = prov.bbox

                raw_pic_rect = fitz.Rect(
                    bbox.l,
                    page_height - bbox.t,
                    bbox.r,
                    page_height - bbox.b,
                )

                # 排除頁首 Logo
                if raw_pic_rect.y1 < page_height * 0.13:
                    if match:
                        md_edits.append((match.start(), match.end(), ""))
                    continue

                # 排除「純文字雙語段落被 Docling 誤認成 PictureItem」（例如第 5 頁）：
                # 若該區域內幾乎沒有向量線條/點陣圖，卻有超過 250 字的純文字，視為誤判文字塊
                pic_text = page.get_text("text", clip=raw_pic_rect).strip()
                has_raster = any(
                    r.intersects(raw_pic_rect)
                    for img_info in page.get_images(full=True)
                    for r in page.get_image_rects(img_info[0])
                )
                drawings_in_pic = [
                    d for d in page.get_drawings()
                    if d.get("color") is not None and raw_pic_rect.intersects(d["rect"])
                ]
                if len(pic_text) > 250 and not has_raster and len(drawings_in_pic) < 4:
                    if match:
                        md_edits.append((match.start(), match.end(), ""))
                    continue

                clip_rect = _expand_to_enclosing_table(raw_pic_rect, page, page_no)
                if _is_already_captured(page_no, clip_rect):
                    if match:
                        md_edits.append((match.start(), match.end(), ""))
                    continue

                png_bytes = _save_visual_pair(page_no, page, clip_rect, "PictureItem")

                # 覆寫 tmp/imgs 內的對應圖片為 300 DPI 高畫質截圖
                if match:
                    img_filename = Path(unquote(match.group(2))).name
                    (imgs_dir / img_filename).write_bytes(png_bytes)

            # --- 情況 B：TableItem ---
            elif isinstance(item, TableItem):
                tbl_match = md_table_matches[tbl_idx] if tbl_idx < len(md_table_matches) else None
                tbl_idx += 1

                if not getattr(item, "prov", None):
                    continue

                prov = item.prov[0]
                page_no = prov.page_no
                page = doc[page_no - 1]
                page_height = page.rect.height
                bbox = prov.bbox

                tbl_rect = fitz.Rect(
                    bbox.l,
                    page_height - bbox.t,
                    bbox.r,
                    page_height - bbox.b,
                )
                if _is_already_captured(page_no, tbl_rect):
                    continue

                # 文字密度護欄：排除純條文與長明細資料表（第 7、9、10 頁等）
                tbl_text = page.get_text("text", clip=tbl_rect).strip()
                tbl_lines = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
                avg_line_len = (sum(len(ln) for ln in tbl_lines) / len(tbl_lines)) if tbl_lines else 0
                if len(tbl_text) > 550 and avg_line_len > 18:
                    continue

                step_boxes, arrow_diagonals, img_rects = _get_page_vector_features(page_no, page)

                inner_tbl_rect = fitz.Rect(
                    tbl_rect.x0 + 4,
                    tbl_rect.y0 + 4,
                    tbl_rect.x1 - 4,
                    tbl_rect.y1 - 4,
                )
                boxes_inside = [
                    r for r in step_boxes
                    if inner_tbl_rect.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
                ]
                arrows_inside = [
                    r for r in arrow_diagonals
                    if inner_tbl_rect.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
                ]
                imgs_inside = [
                    r for r in img_rects
                    if tbl_rect.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
                ]

                # 流程圖判斷：必須有實體嵌入圖，或「>= 3 個獨立步驟方框」且「>= 2 個向量箭頭斜線」
                if imgs_inside or (len(boxes_inside) >= 3 and len(arrows_inside) >= 2):
                    margin = 4.0
                    clip_rect = fitz.Rect(
                        tbl_rect.x0 - margin,
                        tbl_rect.y0 - margin,
                        tbl_rect.x1 + margin,
                        tbl_rect.y1 + margin,
                    )
                    clip_rect.intersect(page.rect)

                    png_bytes = _save_visual_pair(page_no, page, clip_rect, "Vector-in-Table")
                    flow_img_name = f"table_flow_p{page_no:03d}_{page_crop_counter[page_no]:02d}.png"
                    (imgs_dir / flow_img_name).write_bytes(png_bytes)

                    # 在該表格的原始 Markdown 位置後方緊接插入流程圖標記，維持 100% 文件閱讀順序
                    if tbl_match:
                        insert_pos = tbl_match.end()
                        md_edits.append(
                            (insert_pos, insert_pos, f"\n![Table Flowchart Page {page_no}]({flow_img_name})\n")
                        )
                    else:
                        raw_md_text += f"\n\n![Table Flowchart Page {page_no}]({flow_img_name})\n"

        # 由後往前套用所有位置編輯，確保索引位置完全不偏移
        for start, end, replacement in sorted(md_edits, key=lambda x: x[0], reverse=True):
            raw_md_text = raw_md_text[:start] + replacement + raw_md_text[end:]

        raw_md_path.write_text(raw_md_text, encoding="utf-8")
        doc.close()
        return raw_md_text, ordered_visual_meta
    
    """def _step2_docling_convert(
        self,
        pdf_path: Path,
        raw_md_path: Path,
        imgs_dir: Path,
        doc_stem: str,
    ) -> tuple[str, List[Dict[str, object]]]:
        
        #階段 2：
        #1. 執行 Docling AI 版面解析並用 PyMuPDF 300 DPI 高畫質重繪局部 PictureItem。
        #2. 獨立遍歷 PictureItem，將「300 DPI 局部裁切圖」與「250 DPI 整頁截圖」存入 data/page_images/，
        #   並依出現順序回傳每張圖對應的雙圖永久路徑清單（ordered_visual_meta）。
        
        imgs_dir.mkdir(parents=True, exist_ok=True)
        result = self.converter.convert(str(pdf_path))

        result.document.save_as_markdown(
            filename=raw_md_path,
            artifacts_dir=imgs_dir,
            image_mode=ImageRefMode.REFERENCED,
        )
        raw_md_text = raw_md_path.read_text(encoding="utf-8")

        doc = fitz.open(str(pdf_path))

        picture_items = [
            item
            for item, _ in result.document.iterate_items()
            if isinstance(item, PictureItem)
        ]
        print(f"[Parser] Docling detected {len(picture_items)} PictureItem(s) in {doc_stem}.")

        doc_hash = hashlib.md5(doc_stem.encode("utf-8")).hexdigest()[:8]
        permanent_save_dir = PAGE_IMAGES_DIR / f"{doc_stem}_{doc_hash}"

        full_page_paths: Dict[int, str] = {}
        page_crop_counter: Dict[int, int] = {}
        # 按 PictureItem 出現順序記錄每張圖的 {"page": int, "crop_image": str, "full_image": str}
        ordered_visual_meta: List[Dict[str, object]] = []

        # 1. 儲存永久局部裁切圖與整頁截圖
        for pic_item in picture_items:
            if not pic_item.prov:
                ordered_visual_meta.append({})
                continue
            prov = pic_item.prov[0]
            page_no = prov.page_no
            page = doc[page_no - 1]
            page_height = page.rect.height
            bbox = prov.bbox

            clip_rect = fitz.Rect(
                bbox.l,
                page_height - bbox.t,
                bbox.r,
                page_height - bbox.b,
            )
            clip_rect.intersect(page.rect)

            permanent_save_dir.mkdir(parents=True, exist_ok=True)
            page_crop_counter[page_no] = page_crop_counter.get(page_no, 0) + 1
            crop_idx = page_crop_counter[page_no]

            # 儲存 300 DPI 局部裁切圖至永久資料夾
            perm_crop_path = permanent_save_dir / f"page_{page_no:03d}_crop_{crop_idx:02d}.png"
            pix_crop = page.get_pixmap(clip=clip_rect, dpi=300)
            pix_crop.save(str(perm_crop_path))

            # 儲存 250 DPI 整頁截圖至永久資料夾（每頁僅存一次）
            if page_no not in full_page_paths:
                perm_full_path = permanent_save_dir / f"page_{page_no:03d}_full.png"
                pix_full = page.get_pixmap(dpi=300)
                pix_full.save(str(perm_full_path))
                full_page_paths[page_no] = perm_full_path.as_posix()
                print(f"[Parser] Saved permanent full-page screenshot: {perm_full_path}")
            raw_page_text = page.get_text("text").strip()
            ordered_visual_meta.append(
                {
                    "page": page_no,
                    "crop_image": perm_crop_path.as_posix(),
                    "full_image": full_page_paths[page_no],
                    "page_text": raw_page_text,
                }
            )
            print(f"[Parser] Saved permanent cropped picture: {perm_crop_path}")

        # 2. 同步覆寫 tmp/imgs 內的佔位圖供 _step4 VLM 生成圖說
        exported_imgs = sorted(imgs_dir.glob("*.png"))
        for pic_item, tmp_img_file in zip(picture_items, exported_imgs):
            if not pic_item.prov:
                continue
            prov = pic_item.prov[0]
            page = doc[prov.page_no - 1]
            page_height = page.rect.height
            bbox = prov.bbox
            clip_rect = fitz.Rect(
                bbox.l,
                page_height - bbox.t,
                bbox.r,
                page_height - bbox.b,
            )
            clip_rect.intersect(page.rect)
            pix = page.get_pixmap(clip=clip_rect, dpi=300)
            pix.save(str(tmp_img_file))

        doc.close()
        return raw_md_text, ordered_visual_meta"""

    def _step3_unbox_long_cells(
        self, md_text: str, unboxed_md_path: Path, max_cell_len: int = 250
    ) -> str:
        """
        階段 3：後處理雙重防護，還原被誤包進單一表格儲存格的長內文，並儲存至 tmp。
        """
        cleaned_lines = []
        for line in md_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [c.strip() for c in stripped.strip("|").split("|")]
                non_empty_cells = [c for c in cells if c]
                if len(non_empty_cells) == 1 and len(non_empty_cells[0]) > max_cell_len:
                    restored_text = non_empty_cells[0].replace("<br>", "\n")
                    cleaned_lines.append(f"\n{restored_text}\n")
                    continue
            cleaned_lines.append(line)

        unboxed_text = "\n".join(cleaned_lines)
        unboxed_md_path.write_text(unboxed_text, encoding="utf-8")
        return unboxed_text

    def _get_description_for_img(
        self, img_path: str, context: str = "無", thread_id: str = "default-thread"
    ) -> str:
        isolated_thread_id = f"{thread_id}-{uuid.uuid4().hex[:8]}"
        response = self.agent.get_img_caption(
            question=(
                f"""{context}
                    請作為專業的文件解析專家，精準且完整地提取圖片中的所有視覺資訊，以便後續建立高精度的知識庫檢索索引。請嚴格遵守以下規範：

                    1. **優先採用原生文字字典（消滅形近字誤讀）**：
                    - 上方提供的「PDF 原生文字參考」為該頁的真實文字內容。辨識圖片中的專有名詞、部門名稱、節點文字與文件編號（如 DOC-xxxx）時，**必須以原生文字的拼寫為準**，嚴禁自行腦補或改成形近字。

                    2. **辨識圖片類型並結構化輸出**：
                        - **若為流程圖 / 時序圖 / 甘特圖（如 APQP 階段圖）**：
                        - **標明階段主標題**：若圖面頂部有階段標題（如 `【過程活動-計劃與定義】`），請置於輸出第一行。
                        - **嚴格綁定泳道（過程管理者）**：每個步驟或決策框都必須以 **`[泳道/部門名稱] 節點名稱`** 的格式標註（例如：`[技術/研發] 是否具設計責任？`、`[品保] PPAP 文件準備`），不可混淆上下相鄰泳道的歸屬。
                        - **強制追蹤所有分支與紅色虛線**：遇到菱形決策框（如「是否...？」）時，必須明確拆開列出：
                            - `是 → 指向哪個 [泳道] 節點`
                            - `否（特別注意紅色虛線或退回箭頭）→ 指向哪個 [泳道] 節點`
                        - **列出並行與備註輸出**：說明同一時間軸上哪些階段為並行推進，並完整保留右側或下方「備註 / 輸出」欄位的表單名稱與文件代碼。
                        - **若為系統架構圖 / 組織圖**：
                            - 列出所有模組、層級與階層隸屬關係，並說明資料流或控制流的傳遞方向。
                        - **若為統計圖表 / 數據圖**：
                            - 說明 X/Y 軸定義、圖例類別、關鍵數值與整體趨勢。
                        - **若為一般照片或操作介面截圖**：
                            - 精確描述畫面中的主體物件、介面欄位名稱與狀態。

                    3. **絕對忠於原圖（嚴禁幻覺）**：
                        - 圖片中的所有文字、代碼、英文縮寫、符號必須**一字不差**地保留在描述中。
                        - 看不清楚或圖片未提及的細節請直接略過，嚴禁自行推測或腦補。

                    4. **輸出格式要求**：
                        - 直接輸出結構化的繁體中文分析內容（善用條列式呈現節點與流向），嚴禁包含任何開場白、問候語、結語或詢問句。"""
            ).strip(),
            img_path_or_url=img_path,
            thread_id=isolated_thread_id,
        )
        return response

    def _step4_attach_vlm_captions(
        self,
        md_text: str,
        doc_tmp_dir: Path,
        final_md_path: Path,
        contexts: Dict[str, str],
        thread_id: str,
        ordered_visual_meta: List[Dict[str, object]] | None = None,
    ) -> str:
        """
        階段 4：生成圖片 VLM 描述，並在「每一個描述的正上方」嵌入該張裁切圖與整頁截圖的永久路徑。
        """
        pattern = r"!\[(.*?)\]\((.*?)\)"
        imgs_dir = doc_tmp_dir / "imgs"
        ordered_visual_meta = ordered_visual_meta or []
        img_index = 0

        def _process_caption(match):
            nonlocal img_index
            alt_text = match.group(1) or "Image"
            raw_rel_path = unquote(match.group(2))

            img_filename = Path(raw_rel_path).name
            actual_img_path = (imgs_dir / img_filename).resolve()

            if not actual_img_path.exists():
                raise FileNotFoundError(f"在 imgs 資料夾中找不到圖片：{actual_img_path}")

            img_b64 = base64.b64encode(actual_img_path.read_bytes()).decode("utf-8")
            img_data_url = f"data:image/png;base64,{img_b64}"
            display_path = actual_img_path.as_posix()

            meta_dict = {}
            raw_page_text = "無"
            if img_index < len(ordered_visual_meta) and ordered_visual_meta[img_index]:
                meta_dict = dict(ordered_visual_meta[img_index])
                raw_page_text = meta_dict.pop("page_text", "無") or "無"

            caption = self._get_description_for_img(
                img_data_url,
                context=f"本頁 PDF 原生文字參考（請優先採用此處的專有名詞拼寫）：\n{raw_page_text}",
                thread_id=thread_id,
            )

            # 取出該張圖片對應的永久裁切圖與整頁截圖路徑，放在此描述正上方
            meta_tag = ""
            #if img_index < len(ordered_visual_meta) and ordered_visual_meta[img_index]:
            if meta_dict:
                meta_json = json.dumps(meta_dict, ensure_ascii=False)
                meta_tag = f"<!-- PAGE_VISUAL_META: {meta_json} -->\n"
            img_index += 1

            return f"{meta_tag}![{alt_text}]({display_path})\n*({caption})*\n\n"

        final_content = re.sub(pattern, _process_caption, md_text)
        final_md_path.write_text(final_content, encoding="utf-8")
        return final_content

    def parse(
        self,
        files,
        contexts: Dict[str, str] = None,
        thread_id: str = "default-thread",
    ) -> List[str] | str:
        if not files:
            return "Please upload file first"

        contexts = contexts or {}
        raw_contents = []

        for file in files:
            file_path = file.name if hasattr(file, "name") else str(file)
            filename = Path(file_path).name
            stem = Path(file_path).stem

            doc_tmp_dir = tmp_dir / stem
            doc_tmp_dir.mkdir(parents=True, exist_ok=True)

            cleaned_pdf_path = doc_tmp_dir / "01_cleaned.pdf"
            raw_md_path = doc_tmp_dir / "02_docling_raw.md"
            imgs_dir = doc_tmp_dir / "imgs"
            unboxed_md_path = doc_tmp_dir / "03_unboxed.md"
            final_md_path = doc_tmp_dir / "04_final_with_vlm.md"

            try:
                # 階段 1：去外框並存檔
                processed_pdf = self._step1_remove_watermarks(
                    file_path, cleaned_pdf_path
                )

                # 階段 2：Docling AI OCR 解析 + 局部高畫質裁切 + 流程圖頁整頁截圖
                raw_md, ordered_visual_meta = self._step2_docling_convert(
                    processed_pdf, raw_md_path, imgs_dir, stem
                )

                # 階段 3：後處理拆框並存檔
                unboxed_md = self._step3_unbox_long_cells(raw_md, unboxed_md_path)

                # 階段 4：VLM 生成圖片描述，並在每段描述上方嵌入雙圖永久路徑
                final_content = self._step4_attach_vlm_captions(
                    unboxed_md,
                    doc_tmp_dir,
                    final_md_path,
                    contexts,
                    thread_id,
                    ordered_visual_meta=ordered_visual_meta,
                )

                raw_contents.append(final_content)

            except Exception as e:
                traceback.print_exc()
                return [f"Failed to read {filename}: {e}"]

        return raw_contents