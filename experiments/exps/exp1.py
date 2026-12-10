import json
import re
from pathlib import Path
from typing import List

from tqdm.autonotebook import tqdm

from experiments.exps.exp import Experiment
from src.agent import LangChainAgentManager, RetrievalManager


class Exp1(Experiment):
    def __init__(self):
        super().__init__()
        self.test_set = self.data_dir / "test1.json"
        self.output = self.results_dir / "exp1.json"

        self.retrieval_manager = RetrievalManager()

        self.SYSTEM_PROMPT = """
                請根據**問題**，從使用者提的**參考資料**找出與問題相關的內容，直接提供精簡並準確的解答，避免與問題無關的內容。
                請使用繁體中文回覆。
                如果資料未提供相關資訊，請回答「未提供相關資訊」。
                如果你不知道正確答案，則回答「不知道」
                """.strip()
        self.USER_PROMPT = """
                ### 問題:
                {question}

                ### 參考資料:
                {context}
                """.strip()
        self.JUDGE_SYSTEM_PROMPT = """
                請根據**問題**、**標準解答**、**標準來源**、**模型回答**和**模型檢索來源**，
                作為一名裁判對模型檢索和生成的能力進行評分，回饋格式是「檢索 1~10 分，生成 1~10 分」，盡可能簡短回覆。
                """.strip()
        self.JUDGE_PROMPT = """
                ### 問題
                {query}
                ### 標準解答
                {answer}
                ### 標準來源
                {source}
                ### 模型回答
                {model_answer}
                ### 模型檢索來源
                {model_source}
                """.strip()

        self.agent_manager = LangChainAgentManager(self.SYSTEM_PROMPT)
        self.judge_manager = LangChainAgentManager(self.JUDGE_SYSTEM_PROMPT)

    def showInfo(self):
        print("Exp1: Q&A, questions: 70 ")

    @staticmethod
    def _extract_visual_paths(
        sources: List[dict],
        chunks: List[str] | None = None,
        question: str = "",
        max_full: int = 1,
        max_crops: int = 2,
    ) -> tuple[List[str], List[str]]:
        if not isinstance(sources, list):
            return [], []

        target_page = ""

        # 1. 通用比對：從 metadata 的 stage 或 chunk 內文標題，檢查是否直接出現在問題中
        if question:
            for idx, meta in enumerate(sources):
                if not isinstance(meta, dict) or not meta.get("full_images"):
                    continue
                pages = meta.get("pages", "").split("|")[0].strip()
                if not pages:
                    continue

                # 優先讀 metadata 的 stage；若舊資料庫沒有 stage，則從 chunk 內文抓標題
                candidates = []
                if meta.get("stage"):
                    candidates.append(meta["stage"].strip())

                if chunks and idx < len(chunks):
                    # 抓取 Markdown 標題 (# ...) 或 【...】 標題
                    headings = re.findall(
                        r"(?:^#+\s*(.+)$|【([^】]+)】)", chunks[idx], re.MULTILINE
                    )
                    for h1, h2 in headings:
                        title = (h1 or h2).strip()
                        if title:
                            candidates.append(title)

                for title in candidates:
                    # 去除常見前綴詞（如「過程活動-」），避免影響比對
                    clean_title = re.sub(r"^過程活動[-－—\s]*", "", title).strip()
                    if len(clean_title) >= 2 and clean_title in question:
                        target_page = pages
                        break
                if target_page:
                    break

        # 2. 若無標題直接命中，改用排名加權投票選出主力頁碼
        if not target_page:
            page_scores: dict[str, int] = {}
            weights = [3, 2, 1, 1, 1]
            for idx, meta in enumerate(sources):
                if not isinstance(meta, dict) or not meta.get("full_images"):
                    continue
                pages = [
                    p.strip() for p in meta.get("pages", "").split("|") if p.strip()
                ]
                w = weights[idx] if idx < len(weights) else 1
                for p in pages:
                    page_scores[p] = page_scores.get(p, 0) + w
            if page_scores:
                target_page = max(page_scores, key=page_scores.get)

        if not target_page:
            return [], []

        selected_full: List[str] = []
        selected_crops: List[str] = []

        for meta in sources:
            if not isinstance(meta, dict):
                continue
            pages_in_meta = [
                p.strip() for p in meta.get("pages", "").split("|") if p.strip()
            ]
            if target_page not in pages_in_meta:
                continue

            for p in meta.get("full_images", "").split("|"):
                if (
                    p
                    and Path(p).exists()
                    and p not in selected_full
                    and len(selected_full) < max_full
                ):
                    selected_full.append(p)

            for p in meta.get("crop_images", "").split("|"):
                if (
                    p
                    and Path(p).exists()
                    and p not in selected_crops
                    and len(selected_crops) < max_crops
                ):
                    selected_crops.append(p)

        return selected_full, selected_crops

    def eval(self):
        try:
            evaluation_results = {}
            with open(self.test_set, "r", encoding="utf-8") as f:
                qa_dataset = json.load(f)
                print(f"dataset load successful. total {len(qa_dataset)} Q&A.\n")

            for item_id, data in tqdm(qa_dataset.items(), desc="LLM Judge progress"):
                question = data.get("q", "no question")
                answer = data.get("a", "no answer")
                source = data.get("where", "no source")

                try:
                    relevant_chunks, src = self.retrieval_manager.retrieve(
                        message=question, topK=5
                    )
                    context = "\n\n".join(relevant_chunks)
                except Exception as e:
                    context = f"Failed to Retrieve: {e}"
                    relevant_chunks = []
                    src = []

                # 檢查檢索來源是否命中流程圖雙圖
                # full_imgs, crop_imgs = self._extract_visual_paths(src)
                full_imgs, crop_imgs = self._extract_visual_paths(
                    src, chunks=relevant_chunks, question=question
                )

                if full_imgs or crop_imgs:
                    res = self.agent_manager.get_multimodal_response(
                        question=question,
                        context=context,
                        full_images=full_imgs,
                        crop_images=crop_imgs,
                    )
                else:
                    # 每題使用獨立 thread_id，避免 70 題歷史對話相互干擾
                    res = self.agent_manager.get_response(
                        question=self.USER_PROMPT.format(
                            question=question, context=context
                        ),
                        thread_id=f"eval-agent-{item_id}",
                    )

                judge_res = self.judge_manager.get_response(
                    question=self.JUDGE_PROMPT.format(
                        query=question,
                        answer=answer,
                        source=source,
                        model_answer=res,
                        model_source=src,
                    ),
                    thread_id=f"eval-judge-{item_id}",
                )

                evaluation_results[item_id] = {
                    "question": question,
                    "answer": answer,
                    "source": source,
                    "model_answer": res,
                    "model_source": src,
                    "used_visuals": {
                        "full_images": full_imgs,
                        "crop_images": crop_imgs,
                    },
                    "eval": judge_res,
                }

            with open(self.output, "w", encoding="utf-8") as f:
                json.dump(evaluation_results, f, ensure_ascii=False, indent=4)
            print(f"\nEvaluation finished. Results saved to {self.output}")

        except FileNotFoundError:
            print(f"Dataset {self.test_set} not found\n")
        except json.JSONDecodeError:
            print("JSON format decode error\n")
