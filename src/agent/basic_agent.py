import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List
from urllib.parse import unquote

from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_OLLAMA_MODEL = "gemma3:4b"


def _load_configured_model() -> str:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            model_name = str(data.get("model", "")).strip()
            if model_name:
                return model_name
        except Exception as e:
            print(f"[Warning] Failed to read model from config.json: {e}")
    return DEFAULT_OLLAMA_MODEL

class LangChainAgentManager:
    def __init__(
        self, system_prompt: str = "你是 Langchain Agent ，請盡你所能回答使用者問題。"
    ):
        print("Initializing LangChainAgentManager...")
        self.system_prompt = system_prompt
        self.llm = self._create_llm()
        self.checkpointer = InMemorySaver()
        self.agent = self._create_agent(system_prompt)

    def _create_llm(self) -> ChatOllama:
        """
        2024-06-19: 先暫時 hardcode base_url ，之後再改成從 config.json 或環境變數讀取
        """
        """
        base_url = "http://100.72.168.34:11434/"
        model = os.getenv("OLLAMA_MODEL", "gemma3:12b")
        """
        base_url = os.getenv("OLLAMA_BASE_URL")
        model = _load_configured_model()
        print(f"[LLM] Using model: {model} (base_url: {base_url or 'default'})")

        kwargs = {
            "model": model,
            "temperature": 0,
            "repeat_penalty": 1.15,
            "num_predict": 2048,
        }
        if base_url:
            kwargs["base_url"] = base_url

        return ChatOllama(**kwargs)

    def _create_agent(self, system_prompt) -> Any:
        tools = []
        agent = create_agent(
            self.llm,
            tools,
            checkpointer=self.checkpointer,
            system_prompt=(system_prompt),
        )
        return agent

    def get_response(self, question: str, thread_id: str = "default-thread") -> str:
        config = {"configurable": {"thread_id": thread_id}}
        result = self.agent.invoke(
            {"messages": [HumanMessage(content=question)]}, config
        )

        if isinstance(result, dict) and "messages" in result:
            messages = result["messages"]
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, BaseMessage):
                    return last_msg.content
                return str(last_msg)

        return str(result)

    async def get_stream_response(
        self, question: str, thread_id: str = "default-thread"
    ):
        config = {"configurable": {"thread_id": thread_id}}

        for chunk, metadata in self.agent.stream(
            {"messages": [HumanMessage(content=question)]},
            config,
            stream_mode="messages",
        ):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content

    @staticmethod
    def _encode_image_to_data_url(img_path_or_url: str) -> str:
        if img_path_or_url.startswith(("data:image", "http://", "https://")):
            return img_path_or_url

        clean_path = unquote(img_path_or_url)
        if not os.path.exists(clean_path):
            raise FileNotFoundError(f"找不到圖片檔案：{clean_path}")

        with open(clean_path, "rb") as img_file:
            encoded_string = base64.b64encode(img_file.read()).decode("utf-8")
        ext = os.path.splitext(clean_path)[1].replace(".", "").lower()
        mime_type = (
            f"image/{ext}"
            if ext in ["png", "jpg", "jpeg", "webp"]
            else "image/png"
        )
        return f"data:{mime_type};base64,{encoded_string}"

    def get_img_caption(
        self, question: str, img_path_or_url: str, thread_id: str = "default-thread"
    ):
        img_data = self._encode_image_to_data_url(img_path_or_url)
        message_content = [
            {"type": "text", "text": question},
            {
                "type": "image_url",
                "image_url": {"url": img_data},
            },
        ]
        response = self.llm.invoke([HumanMessage(content=message_content)])
        return response.content if isinstance(response, BaseMessage) else str(response)

    def _build_multimodal_messages(
        self,
        question: str,
        context: str,
        full_images: List[str],
        crop_images: List[str],
    ) -> list:
        image_guide_lines = []
        content_blocks = []
        img_counter = 1

        # 1. 先放入整頁全景圖（建立整體流程拓撲與泳道脈絡）
        for full_path in full_images:
            if Path(full_path).exists():
                data_url = self._encode_image_to_data_url(full_path)
                content_blocks.append(
                    {"type": "image_url", "image_url": {"url": data_url}}
                )
                image_guide_lines.append(
                    f"- 圖 {img_counter}：完整頁面全景圖（請觀察整體流程先後順序、箭頭方向、分支條件與跨單位關係）。"
                )
                img_counter += 1

        # 2. 再放入局部高解析裁切圖（看清節點內部細小文字與文件編號）
        for crop_path in crop_images:
            if Path(crop_path).exists():
                data_url = self._encode_image_to_data_url(crop_path)
                content_blocks.append(
                    {"type": "image_url", "image_url": {"url": data_url}}
                )
                image_guide_lines.append(
                    f"- 圖 {img_counter}：高解析局部放大細節圖（請核對各節點內的精確文字、代碼與狀態）。"
                )
                img_counter += 1

        image_guide = "\n".join(image_guide_lines)
        prompt_text = (
            f"### 附帶視覺圖片說明：\n{image_guide}\n\n"
            f"### 檢索參考文字（Relevant Content）：\n{context}\n\n"
            f"### 使用者問題（User Question）：\n{question}\n\n"
            "請結合上述圖片（交叉比對全景架構與局部細節）與檢索文字，精準、完整地回答使用者問題。"
        )
        content_blocks.insert(0, {"type": "text", "text": prompt_text})

        return [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=content_blocks),
        ]

    async def get_multimodal_stream_response(
        self,
        question: str,
        context: str,
        full_images: List[str],
        crop_images: List[str],
        thread_id: str = "default-thread",
    ):
        """QA 階段命中流程圖頁面時，將「整頁全景圖 + 局部細節圖 + 文字 Context + 問題」一併送交 VLM 串流回答。"""
        messages = self._build_multimodal_messages(
            question=question,
            context=context,
            full_images=full_images,
            crop_images=crop_images,
        )
        async for chunk in self.llm.astream(messages):
            if hasattr(chunk, "content") and chunk.content:
                yield chunk.content

    def get_multimodal_response(
        self,
        question: str,
        context: str,
        full_images: List[str],
        crop_images: List[str],
    ) -> str:
        """同步版雙圖多模態問答，供 experiments/exp1.py 評估腳本呼叫"""
        messages = self._build_multimodal_messages(
            question=question,
            context=context,
            full_images=full_images,
            crop_images=crop_images,
        )
        response = self.llm.invoke(messages)
        return response.content if isinstance(response, BaseMessage) else str(response)

    def warmup(self):
        print("Warming up LLM model...")
        try:
            self.llm.invoke("ping")
            print("LLM model warmed up successfully.")
        except Exception as e:
            print(f"Failed to warm up LLM: {e}")
