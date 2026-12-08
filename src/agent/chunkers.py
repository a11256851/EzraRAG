from abc import ABC, abstractmethod
import json
import re
from typing import Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

VISUAL_META_PATTERN = re.compile(r"<!--\s*PAGE_VISUAL_META:\s*(\{.*?\})\s*-->")
TMP_IMG_LINK_PATTERN = re.compile(r"!\[.*?\]\(.*?/tmp/.*?\)")


def extract_and_clean_visual_meta(raw_text: str) -> Tuple[str, Dict[str, str]]:
    """
    從單一 Chunk 內文提取所有 PAGE_VISUAL_META 標記：
    1. 收集所有不重複的頁碼、整頁截圖路徑 (full_images) 與局部裁切圖路徑 (crop_images)，以 '|' 分隔存為字串。
    2. 清除內文中的 HTML 註解標記與失效的 tmp 圖片連結，保持送入 Embedding / BM25 的文本純淨。
    """
    pages: List[str] = []
    full_images: List[str] = []
    crop_images: List[str] = []

    for match in VISUAL_META_PATTERN.finditer(raw_text):
        try:
            data = json.loads(match.group(1))
            page_str = str(data.get("page", "")).strip()
            full_img = str(data.get("full_image", "")).strip()
            crop_img = str(data.get("crop_image", "")).strip()

            if page_str and page_str not in pages:
                pages.append(page_str)
            if full_img and full_img not in full_images:
                full_images.append(full_img)
            if crop_img and crop_img not in crop_images:
                crop_images.append(crop_img)
        except json.JSONDecodeError:
            continue

    # 清除 HTML 註解與 tmp 臨時路徑連結，避免污染語意向量與關鍵字分數
    cleaned_text = VISUAL_META_PATTERN.sub("", raw_text)
    cleaned_text = TMP_IMG_LINK_PATTERN.sub("", cleaned_text)
    # 整理多餘空行
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()

    visual_meta = {
        "pages": "|".join(pages),
        "full_images": "|".join(full_images),
        "crop_images": "|".join(crop_images),
    }
    return cleaned_text, visual_meta


class ChunkingStrategy(ABC):
    @abstractmethod
    def chunk(self, text: str) -> Tuple[Dict, List[Dict]]:
        pass
class Plain_text_chunker(ChunkingStrategy):
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )

    @staticmethod
    def _detect_heading(text: str) -> str:
        """
        通用標題偵測：由上而下掃描區塊，抓出最後一個出現的標題作為當前語境錨點。
        支援：Markdown 標題 (#)、全形括號標題 (【...】)、常見章節編號。
        """
        heading_patterns = [
            re.compile(r"^#{1,4}\s+(.+)$"),  # Markdown 標題 (# 標題)
            re.compile(r"^(【[^】]{2,40}】)"),  # 全形括號標題 (【過程活動-計劃與定義】)
            re.compile(
                r"^((?:第[一二三四五六七八九十百]+[章節篇]|[一二三四五六七八九十]+、|\d+(?:\.\d+)*\s+)[^\n]{2,35})$"
            ),  # 章節編號
        ]

        detected = ""
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or len(stripped) > 50:
                continue
            for pat in heading_patterns:
                m = pat.match(stripped)
                if m:
                    detected = m.group(1).strip()
                    break
        return detected

    def chunk(self, text: str, filename: str = "Unknown") -> Tuple[Dict, List[Dict]]:
        metadata = {"title": filename}
        chunks = []

        if not text or not text.strip():
            print(f"[Warning] File {filename} is empty.")
            return metadata, chunks

        # 1. 先以 PAGE_VISUAL_META 為邊界拆分，保留捕獲組以便提取每段所屬的雙圖路徑
        split_pattern = re.compile(r"(<!--\s*PAGE_VISUAL_META:\s*\{.*?\}\s*-->)")
        segments = split_pattern.split(text)

        # 建立 (區塊純文字, 繼承的 visual_meta) 清單
        inherited_blocks: List[Tuple[str, Dict[str, str]]] = []
        current_meta = {"pages": "", "full_images": "", "crop_images": ""}

        for seg in segments:
            if not seg or not seg.strip():
                continue

            if VISUAL_META_PATTERN.match(seg.strip()):
                _, current_meta = extract_and_clean_visual_meta(seg)
            else:
                clean_seg = TMP_IMG_LINK_PATTERN.sub("", seg)
                clean_seg = re.sub(r"\n{3,}", "\n\n", clean_seg).strip()
                if clean_seg:
                    inherited_blocks.append((clean_seg, dict(current_meta)))

        # 2. 對每個區塊進行細粒度切分，所有子 Chunk 皆繼承 visual_meta 與當前標題錨點
        part_idx = 1
        current_heading = ""

        for block_text, block_meta in inherited_blocks:
            sub_docs = self.text_splitter.split_text(block_text)
            for doc in sub_docs:
                doc = doc.strip()
                if not doc:
                    continue

                new_heading = self._detect_heading(doc)
                if new_heading:
                    current_heading = new_heading
                    anchored_doc = doc
                elif current_heading and current_heading not in doc:
                    anchored_doc = f"[所屬章節：{current_heading}]\n{doc}"
                else:
                    anchored_doc = doc

                chunks.append(
                    {
                        "article": f"{filename} _ Part {part_idx}",
                        "content": anchored_doc,
                        "stage": current_heading,
                        **block_meta,
                    }
                )
                part_idx += 1

        return metadata, chunks
"""
class Plain_text_chunker(ChunkingStrategy):

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", "。", "，", " ", ""],
        )

    def chunk(self, text: str, filename: str = "Unknown") -> Tuple[Dict, List[Dict]]:
        metadata = {"title": filename}
        chunks = []

        if not text or not text.strip():
            print(f"[Warning] File {filename} is empty.")
            return metadata, chunks

        # 1. 先以 PAGE_VISUAL_META 為邊界拆分，保留捕獲組以便提取每段所屬的雙圖路徑
        split_pattern = re.compile(r"(<!--\s*PAGE_VISUAL_META:\s*\{.*?\}\s*-->)")
        segments = split_pattern.split(text)

        # 建立 (區塊純文字, 繼承的 visual_meta) 清單
        inherited_blocks: List[Tuple[str, Dict[str, str]]] = []
        current_meta = {"pages": "", "full_images": "", "crop_images": ""}

        for seg in segments:
            if not seg or not seg.strip():
                continue

            if VISUAL_META_PATTERN.match(seg.strip()):
                # 更新當前區段所屬的圖片 metadata
                _, current_meta = extract_and_clean_visual_meta(seg)
            else:
                # 清除殘留的 tmp 圖片連結，並與當前 visual_meta 綁定
                clean_seg = TMP_IMG_LINK_PATTERN.sub("", seg)
                clean_seg = re.sub(r"\n{3,}", "\n\n", clean_seg).strip()
                if clean_seg:
                    inherited_blocks.append((clean_seg, dict(current_meta)))

        # 2. 對每個區塊進行細粒度切分，所有子 Chunk 皆繼承該區塊的 visual_meta
        part_idx = 1
        for block_text, block_meta in inherited_blocks:
            sub_docs = self.text_splitter.split_text(block_text)
            for doc in sub_docs:
                doc = doc.strip()
                if not doc:
                    continue
                chunks.append(
                    {
                        "article": f"{filename} _ Part {part_idx}",
                        "content": doc,
                        **block_meta,
                    }
                )
                part_idx += 1

        return metadata, chunks
"""
class School_rules_chunker(ChunkingStrategy):
    def chunk(self, text: str) -> Tuple[Dict, List[Dict]]:
        metadata = {}
        chunks = []

        lines = text.split("\n")
        metadata["title"] = "Untitled"

        for idx, line in enumerate(lines):
            cleaned_line = line.strip().replace("`", "")
            if not cleaned_line:
                continue

            title_match = re.search(r"^#+\s*(.*)", cleaned_line)
            if title_match:
                metadata["title"] = title_match.group(1).strip()
            else:
                metadata["title"] = cleaned_line
            break

        dates = []
        date_pattern = re.compile(r"^\s*([`\d一二三四五六七八九十百]+.*年.*日.*通過.*)")
        i = 1
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue

            line = re.sub(r"^[^\d一二三四五六七八九十百]*", "", line)
            cleaned_line = line.replace("`", "")
            if date_pattern.match(cleaned_line):
                dates.append(cleaned_line)
            else:
                break
            i += 1

        metadata["date"] = dates[-1] if len(dates) >= 1 else "Unknown Date"
        if metadata["date"] != "Unknown Date":
            metadata["date"] = metadata["date"].replace(" ", "")

        metadata["year"] = (
            re.search(r"([`\d一二三四五六七八九十百]+)年", metadata["date"]).group(1)
            if re.search(r"([`\d一二三四五六七八九十百]+)年", metadata["date"])
            else "Unknown Year"
        )
        metadata["month"] = (
            re.search(r"([`\d一二三四五六七八九十]+)月", metadata["date"]).group(1)
            if re.search(r"([`\d一二三四五六七八九十]+)月", metadata["date"])
            else "Unknown Month"
        )
        metadata["day"] = (
            re.search(r"([`\d一二三四五六七八九十]+)日", metadata["date"]).group(1)
            if re.search(r"([`\d一二三四五六七八九十]+)日", metadata["date"])
            else "Unknown Day"
        )

        # Extract Chunks (Articles)
        current_chunk = None
        article_patternA = re.compile(
            r"^\s*(?:-\s*)?(第?[一二三四五六七八九十百]+條)\s*"
        )
        article_patternB = re.compile(r"^\s*(?:-\s*)?([一二三四五六七八九十百]+、)\s*")
        patten_check = r"- 第[\d一二三四五六七八九十百]+條"
        article_pattern = (
            article_patternA if re.search(patten_check, text) else article_patternB
        )

        def _finalize_article_chunk(raw_chunk: Dict) -> Dict:
            cleaned_content, visual_meta = extract_and_clean_visual_meta(
                raw_chunk["content"]
            )
            return {
                "article": raw_chunk["article"],
                "content": cleaned_content,
                **visual_meta,
            }

        for line in lines[i:]:
            line = line.strip()
            if not line:
                continue

            cleaned_line = line.replace("`", "")
            match = article_pattern.match(cleaned_line)

            if match:
                if current_chunk:
                    chunks.append(_finalize_article_chunk(current_chunk))

                article_title = metadata["title"] + " > " + match.group(1)
                content_start = match.end()
                current_chunk = {
                    "article": article_title,
                    "content": cleaned_line[content_start:].strip(),
                }
            elif current_chunk:
                current_chunk["content"] += "\n" + line.replace("`", "")

        if current_chunk:
            chunks.append(_finalize_article_chunk(current_chunk))

        return metadata, chunks