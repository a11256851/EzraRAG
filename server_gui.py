import ipaddress
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import webbrowser
import ctypes
from pathlib import Path


from PyQt6.QtCore import QProcess, QProcessEnvironment, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor,QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

DEFAULT_CONFIG = {
    "model": "gemma3:4b",
    "server_ips": ["127.0.0.1"],
    "server_port": 9000,
}
# 取得安裝根目錄（相容開發環境與 PyInstaller 打包後的路徑）
if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent.parent
else:
    ROOT_DIR = Path(__file__).resolve().parent

APP_DIR = ROOT_DIR / "app"
UV_EXE = ROOT_DIR / "bin" / "uv.exe"
VENV_PYTHON = APP_DIR / ".venv" / "Scripts" / "python.exe"


def start_backend():
    # 使用 --no-sync 避免每次啟動都聯網檢查，直接用建好的 .venv 啟動
    # 並設定 CREATE_NO_WINDOW 隱藏後端黑框，將輸出導向 GUI 的 Log 視窗
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"  # 強制 Windows 下使用 UTF-8，避免中文路徑或 log 編碼炸裂

    process = subprocess.Popen(
        [str(VENV_PYTHON), "main.py"],
        cwd=str(APP_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    return process


def load_app_config(config_path: Path) -> dict:
    if not config_path.exists():
        save_app_config(config_path, DEFAULT_CONFIG)
        return dict(DEFAULT_CONFIG)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        model = (
            str(data.get("model", DEFAULT_CONFIG["model"])).strip()
            or DEFAULT_CONFIG["model"]
        )
        raw_ips = data.get("server_ips", DEFAULT_CONFIG["server_ips"])
        ips = []
        if isinstance(raw_ips, list):
            for ip in raw_ips:
                val = str(ip).strip()
                if not val:
                    continue
                if val.lower() == "localhost":
                    val = "127.0.0.1"
                if val not in ips:
                    ips.append(val)
        if not ips:
            ips = list(DEFAULT_CONFIG["server_ips"])

        port = int(data.get("server_port", DEFAULT_CONFIG["server_port"]))
        if not (80 <= port <= 65535):
            port = DEFAULT_CONFIG["server_port"]

        return {
            "model": model,
            "server_ips": ips,
            "server_port": port,
        }
    except Exception:
        return dict(DEFAULT_CONFIG)


def save_app_config(config_path: Path, config_data: dict) -> None:
    config_path.write_text(
        json.dumps(config_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


class OllamaListWorker(QThread):
    """背景執行 ollama list，避免查詢模型時卡住 PyQt6 主畫面"""

    finished_signal = pyqtSignal(list, str)

    def run(self):
        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            self.finished_signal.emit(
                [], "找不到 ollama 指令，請確認已安裝 Ollama 或手動輸入模型名稱。"
            )
            return

        try:
            creation_flags = (
                subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
            )
            proc = subprocess.run(
                [ollama_bin, "list"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                creationflags=creation_flags,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout).strip() or "ollama list 執行失敗"
                self.finished_signal.emit([], f"無法取得本機模型清單：{err_msg}")
                return

            models = []
            for idx, line in enumerate(proc.stdout.splitlines()):
                stripped = line.strip()
                if not stripped:
                    continue
                if idx == 0 and stripped.upper().startswith("NAME"):
                    continue
                model_name = stripped.split()[0].strip()
                if model_name and model_name not in models:
                    models.append(model_name)

            if models:
                self.finished_signal.emit(
                    models, f"已從本機 Ollama 載入 {len(models)} 個模型。"
                )
            else:
                self.finished_signal.emit(
                    [], "本機尚未安裝任何 Ollama 模型，可手動輸入名稱。"
                )
        except subprocess.TimeoutExpired:
            self.finished_signal.emit(
                [], "執行 ollama list 逾時，請確認 Ollama 服務狀態或手動輸入。"
            )
        except Exception as e:
            self.finished_signal.emit([], f"讀取模型清單發生錯誤：{e}")


class SettingsDialog(QDialog):
    def __init__(self, config_path: Path, parent=None):
        super().__init__(parent)
        self.config_path = config_path
        self.current_config = load_app_config(config_path)
        self.worker: OllamaListWorker | None = None

        self.setWindowTitle("伺服器與模型設定")
        self.resize(480, 360)
        self.setMinimumWidth(420)

        self._init_ui()
        self._apply_styles()
        self._refresh_ollama_models()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        form_layout = QFormLayout()
        form_layout.setSpacing(12)
        form_layout.setLabelAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
        )

        # 1. 模型選擇列
        model_row = QHBoxLayout()
        model_row.setSpacing(8)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.addItem(self.current_config["model"])
        self.model_combo.setCurrentText(self.current_config["model"])

        self.refresh_btn = QPushButton("重新整理")
        self.refresh_btn.setObjectName("SecondaryBtn")
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.setFixedWidth(84)
        self.refresh_btn.clicked.connect(self._refresh_ollama_models)

        model_row.addWidget(self.model_combo, stretch=1)
        model_row.addWidget(self.refresh_btn)

        model_container = QVBoxLayout()
        model_container.setSpacing(4)
        model_container.addLayout(model_row)

        self.model_hint_label = QLabel("正在執行 ollama list 偵測模型...")
        self.model_hint_label.setObjectName("HintLabel")
        model_container.addWidget(self.model_hint_label)

        form_layout.addRow("預設模型：", model_container)

        # 2. 伺服器 IP 設定
        ip_container = QVBoxLayout()
        ip_container.setSpacing(4)

        self.ips_input = QPlainTextEdit()
        self.ips_input.setPlaceholderText(
            "請輸入伺服器監聽 IP，每行一個\n例如：\n127.0.0.1\n0.0.0.0"
        )
        self.ips_input.setPlainText("\n".join(self.current_config["server_ips"]))
        self.ips_input.setFixedHeight(105)

        ip_hint = QLabel(
            "可設定多個 IP，請以「換行」分隔（例如 127.0.0.1 或區網 IP）。"
        )
        ip_hint.setObjectName("HintLabel")

        ip_container.addWidget(self.ips_input)
        ip_container.addWidget(ip_hint)
        form_layout.addRow("伺服器 IP：", ip_container)

        # 3. 伺服器 Port 設定
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(self.current_config["server_port"])
        self.port_spin.setFixedWidth(120)
        form_layout.addRow("伺服器 Port：", self.port_spin)

        layout.addLayout(form_layout)
        layout.addStretch()

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.button(QDialogButtonBox.StandardButton.Save).setText("儲存設定")
        button_box.button(QDialogButtonBox.StandardButton.Save).setObjectName(
            "PrimaryBtn"
        )
        button_box.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        button_box.button(QDialogButtonBox.StandardButton.Cancel).setObjectName(
            "SecondaryBtn"
        )
        button_box.accepted.connect(self._on_save)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _apply_styles(self):
        self.setStyleSheet("""
            QDialog {
                background-color: #f7f9fb;
            }
            QLabel {
                font-size: 13px;
                color: #191c1e;
            }
            QLabel#HintLabel {
                font-size: 11px;
                color: #737686;
            }
            QComboBox, QPlainTextEdit, QSpinBox {
                background-color: #ffffff;
                border: 1px solid #c3c6d7;
                border-radius: 6px;
                padding: 6px 8px;
                font-size: 13px;
                color: #000000;
            }
            QComboBox QLineEdit {
                background-color: #ffffff;
                color: #000000;
                selection-background-color: #dbe1ff;
                selection-color: #000000;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff;
                color: #000000;
                border: 1px solid #c3c6d7;
                selection-background-color: #dbe1ff;
                selection-color: #000000;
                outline: 0;
            }
            QComboBox QAbstractItemView::item {
                color: #000000;
                background-color: #ffffff;
                padding: 6px 8px;
            }
            QComboBox QAbstractItemView::item:hover,
            QComboBox QAbstractItemView::item:selected {
                background-color: #dbe1ff;
                color: #000000;
            }
            QPushButton {
                padding: 7px 14px;
                border-radius: 6px;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton#PrimaryBtn {
                background-color: #004ac6;
                color: #ffffff;
                border: none;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #003ea8;
            }
            QPushButton#SecondaryBtn {
                background-color: #ffffff;
                color: #434655;
                border: 1px solid #c3c6d7;
            }
            QPushButton#SecondaryBtn:hover {
                background-color: #eceef0;
            }
        """)

    def _refresh_ollama_models(self):
        if self.worker and self.worker.isRunning():
            return
        self.refresh_btn.setEnabled(False)
        self.model_hint_label.setText("正在執行 ollama list 偵測模型...")

        self.worker = OllamaListWorker(self)
        self.worker.finished_signal.connect(self._on_models_loaded)
        self.worker.start()

    def _on_models_loaded(self, models: list, status_msg: str):
        self.refresh_btn.setEnabled(True)
        self.model_hint_label.setText(status_msg)

        typed_text = self.model_combo.currentText().strip()
        self.model_combo.clear()

        combined = list(models)
        if typed_text and typed_text not in combined:
            combined.insert(0, typed_text)
        if not combined:
            combined = [DEFAULT_CONFIG["model"]]

        self.model_combo.addItems(combined)
        if typed_text:
            self.model_combo.setCurrentText(typed_text)

    @staticmethod
    def _validate_ip(ip_str: str) -> bool:
        if ip_str.lower() == "localhost":
            return True
        try:
            ipaddress.ip_address(ip_str)
            return True
        except ValueError:
            return False

    def _on_save(self):
        selected_model = self.model_combo.currentText().strip()
        if not selected_model:
            QMessageBox.warning(self, "設定錯誤", "請選擇或輸入一個模型名稱。")
            return

        raw_lines = self.ips_input.toPlainText().splitlines()
        cleaned_ips = []
        for line in raw_lines:
            ip_val = line.strip()
            if not ip_val:
                continue
            if not self._validate_ip(ip_val):
                QMessageBox.warning(
                    self,
                    "IP 格式錯誤",
                    f"無效的 IP 位址：「{ip_val}」\n請確認每行僅包含一個合法的 IPv4 / IPv6 位址。",
                )
                return
            if ip_val.lower() == "localhost":
                ip_val = "127.0.0.1"
            if ip_val not in cleaned_ips:
                cleaned_ips.append(ip_val)

        if not cleaned_ips:
            QMessageBox.warning(
                self, "設定錯誤", "請至少輸入一個伺服器 IP（例如 127.0.0.1）。"
            )
            return

        new_config = {
            "model": selected_model,
            "server_ips": cleaned_ips,
            "server_port": self.port_spin.value(),
        }
        save_app_config(self.config_path, new_config)
        self.accept()


class ServerControlWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        if getattr(sys, "frozen", False):
            self.project_dir = Path(sys.executable).resolve().parent
        else:
            self.project_dir = Path(__file__).resolve().parent

        self.config_path = self.project_dir / "config.json"
        self.config = load_app_config(self.config_path)

        self.process: QProcess | None = None
        self.is_stopping = False
        self.server_url = self._build_default_url()

        self.setWindowTitle("AI 知識庫系統 - FastAPI 伺服器控制台")
        self.resize(900, 560)
        self.setMinimumSize(760, 440)

        self._init_ui()
        self._apply_styles()

    def _build_default_url(self) -> str:
        ips = self.config.get("server_ips", [])
        if not ips:
            raise ValueError("config.json 尚未設定 server_ips")
        first_ip = ips[0]
        if first_ip == "0.0.0.0":
            first_ip = "127.0.0.1"
        elif ":" in first_ip and not first_ip.startswith("["):
            first_ip = f"[{first_ip}]"
        port = self.config.get("server_port", 9000)
        return f"http://{first_ip}:{port}"

    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(14)

        # 1. 頂部標題與狀態列
        header_layout = QHBoxLayout()

        title_label = QLabel("AI 知識庫後端伺服器控制台")
        title_label.setObjectName("TitleLabel")

        header_layout.addWidget(title_label)
        header_layout.addStretch()

        self.status_badge = QLabel("● 已停止")
        self.status_badge.setObjectName("StatusStopped")
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_badge.setFixedHeight(32)
        header_layout.addWidget(self.status_badge)

        main_layout.addLayout(header_layout)

        # 2. 操作按鈕列
        control_card = QWidget()
        control_card.setObjectName("ControlCard")
        control_layout = QHBoxLayout(control_card)
        control_layout.setContentsMargins(16, 12, 16, 12)
        control_layout.setSpacing(10)

        self.start_btn = QPushButton("啟動伺服器")
        self.start_btn.setObjectName("StartBtn")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_server)

        self.stop_btn = QPushButton("關閉伺服器")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_server)

        self.force_stop_btn = QPushButton("強制關閉")
        self.force_stop_btn.setObjectName("ForceStopBtn")
        self.force_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.force_stop_btn.setEnabled(False)
        self.force_stop_btn.clicked.connect(self.force_stop_server)

        self.settings_btn = QPushButton("設定")
        self.settings_btn.setObjectName("SettingsBtn")
        self.settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_btn.clicked.connect(self.open_settings)

        self.open_chat_btn = QPushButton("開啟問答網頁")
        self.open_chat_btn.setObjectName("LinkBtn")
        self.open_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_chat_btn.setEnabled(False)
        self.open_chat_btn.clicked.connect(lambda: self._open_browser("/"))

        self.open_editor_btn = QPushButton("開啟文件管理")
        self.open_editor_btn.setObjectName("LinkBtn")
        self.open_editor_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_editor_btn.setEnabled(False)
        self.open_editor_btn.clicked.connect(
            lambda: self._open_browser("/file_Management")
        )

        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.force_stop_btn)
        control_layout.addWidget(self.settings_btn)
        control_layout.addStretch()
        control_layout.addWidget(self.open_chat_btn)
        control_layout.addWidget(self.open_editor_btn)

        main_layout.addWidget(control_card)

        # 3. 終端日誌標題與清除鈕
        log_header = QHBoxLayout()
        log_title = QLabel("即時執行日誌")
        log_title.setObjectName("SectionLabel")

        clear_log_btn = QPushButton("清除日誌")
        clear_log_btn.setObjectName("SecondaryBtn")
        clear_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_log_btn.clicked.connect(self._clear_log)

        log_header.addWidget(log_title)
        log_header.addStretch()
        log_header.addWidget(clear_log_btn)
        main_layout.addLayout(log_header)

        # 4. 終端機日誌輸出區
        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setObjectName("LogConsole")
        self.log_output.setFont(QFont("Consolas", 10))
        self.log_output.document().setMaximumBlockCount(3000)
        main_layout.addWidget(self.log_output, stretch=1)

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f7f9fb;
            }
            QLabel#TitleLabel {
                font-size: 18px;
                font-weight: 700;
                color: #191c1e;
            }
            QLabel#SectionLabel {
                font-size: 13px;
                font-weight: 600;
                color: #434655;
            }
            QLabel#StatusStopped {
                background-color: #ffdad6;
                color: #93000a;
                font-weight: 600;
                font-size: 12px;
                padding: 0 14px;
                border-radius: 16px;
            }
            QLabel#StatusStarting {
                background-color: #fef3c7;
                color: #92400e;
                font-weight: 600;
                font-size: 12px;
                padding: 0 14px;
                border-radius: 16px;
            }
            QLabel#StatusRunning {
                background-color: #dcfce7;
                color: #166534;
                font-weight: 600;
                font-size: 12px;
                padding: 0 14px;
                border-radius: 16px;
            }
            QWidget#ControlCard {
                background-color: #ffffff;
                border: 1px solid #c3c6d7;
                border-radius: 10px;
            }
            QPushButton {
                padding: 8px 14px;
                border-radius: 6px;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton#StartBtn {
                background-color: #004ac6;
                color: #ffffff;
                border: none;
            }
            QPushButton#StartBtn:hover {
                background-color: #003ea8;
            }
            QPushButton#StartBtn:disabled {
                background-color: #b4c5ff;
                color: #ffffff;
            }
            QPushButton#StopBtn {
                background-color: #d97706;
                color: #ffffff;
                border: none;
            }
            QPushButton#StopBtn:hover {
                background-color: #b45309;
            }
            QPushButton#StopBtn:disabled {
                background-color: #e0e3e5;
                color: #8a8d9b;
            }
            QPushButton#ForceStopBtn {
                background-color: #ba1a1a;
                color: #ffffff;
                border: none;
            }
            QPushButton#ForceStopBtn:hover {
                background-color: #93000a;
            }
            QPushButton#ForceStopBtn:disabled {
                background-color: #e0e3e5;
                color: #8a8d9b;
            }
            QPushButton#SettingsBtn {
                background-color: #ffffff;
                color: #191c1e;
                border: 1px solid #c3c6d7;
            }
            QPushButton#SettingsBtn:hover {
                background-color: #eceef0;
            }
            QPushButton#LinkBtn {
                background-color: #dbe1ff;
                color: #003ea8;
                border: 1px solid #b4c5ff;
            }
            QPushButton#LinkBtn:hover {
                background-color: #c7d2fe;
            }
            QPushButton#LinkBtn:disabled {
                background-color: #f2f4f6;
                color: #9ca3af;
                border: 1px solid #e0e3e5;
            }
            QPushButton#SecondaryBtn {
                background-color: #ffffff;
                color: #434655;
                border: 1px solid #c3c6d7;
                padding: 4px 10px;
                font-size: 12px;
            }
            QPushButton#SecondaryBtn:hover {
                background-color: #eceef0;
            }
            QTextEdit#LogConsole {
                background-color: #16181d;
                color: #e5e7eb;
                border: 1px solid #2d3139;
                border-radius: 10px;
                padding: 10px;
            }
        """)

    def open_settings(self):
        dialog = SettingsDialog(self.config_path, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = load_app_config(self.config_path)
            self.server_url = self._build_default_url()
            ips_str = ", ".join(self.config["server_ips"])
            self._append_log(
                f"\n[System] 設定已更新並儲存至 config.json（模型：{self.config['model']} | IP：{ips_str} | Port：{self.config['server_port']}）\n",
                "#60a5fa",
            )
            if (
                self.process
                and self.process.state() != QProcess.ProcessState.NotRunning
            ):
                QMessageBox.information(
                    self,
                    "設定已儲存",
                    "新設定已寫入 config.json，請重新啟動伺服器以套用變更。",
                )

    def _append_log(self, text: str, color: str = "#e5e7eb"):
        if not text:
            return
        cursor = self.log_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color))
        cursor.setCharFormat(fmt)
        cursor.insertText(text)
        self.log_output.setTextCursor(cursor)
        self.log_output.ensureCursorVisible()

    def _clear_log(self):
        self.log_output.clear()

    def _set_ui_state(self, state: str):
        """state: 'stopped' | 'starting' | 'running'"""
        if state == "stopped":
            self.status_badge.setText("● 已停止")
            self.status_badge.setObjectName("StatusStopped")
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.force_stop_btn.setEnabled(False)
            self.open_chat_btn.setEnabled(False)
            self.open_editor_btn.setEnabled(False)
        elif state == "starting":
            self.status_badge.setText("● 啟動與模型載入中...")
            self.status_badge.setObjectName("StatusStarting")
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.force_stop_btn.setEnabled(True)
            self.open_chat_btn.setEnabled(False)
            self.open_editor_btn.setEnabled(False)
        elif state == "running":
            self.status_badge.setText("● 運行中")
            self.status_badge.setObjectName("StatusRunning")
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
            self.force_stop_btn.setEnabled(True)
            self.open_chat_btn.setEnabled(True)
            self.open_editor_btn.setEnabled(True)

        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _detect_server_ready(self, text: str):
        if "Application startup complete" in text:
            self._set_ui_state("running")

    def _resolve_python_command(self) -> tuple[str, list[str]] | None:

        # 1. 優先使用專案內的虛擬環境 Python
        venv_python = self.project_dir / ".venv" / "Scripts" / "python.exe"

        if venv_python.is_file():
            return str(venv_python), ["-u", "main.py"]

        # 2. 開發環境才允許使用目前執行的 Python
        if not getattr(sys, "frozen", False):
            return sys.executable, ["-u", "main.py"]

        return None
    
    def start_server(self):
        if self.process and self.process.state() != QProcess.ProcessState.NotRunning:
            return

        main_file = self.project_dir / "main.py"
        if not main_file.exists():
            QMessageBox.critical(
                self, "找不到檔案", f"在目錄下找不到 main.py：\n{main_file}"
            )
            return

        cmd_info = self._resolve_python_command()
        if cmd_info is None:
            QMessageBox.critical(
                self,
                "找不到執行環境",
                f"找不到虛擬環境 Python ({self.project_dir / '.venv' / 'Scripts' / 'python.exe'}) 或 uv 指令，無法啟動 main.py。",
            )
            return

        program, args = cmd_info
        self.config = load_app_config(self.config_path)
        self.server_url = self._build_default_url()

        self.is_stopping = False
        self._set_ui_state("starting")
        self._append_log(
            f"\n[System] 正在啟動伺服器（模型：{self.config['model']} | IP：{', '.join(self.config['server_ips'])} | Port：{self.config['server_port']}）...\n",
            "#60a5fa",
        )

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(self.project_dir))

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")

        # 避免繼承外部 uv 的 Python 環境設定
        env.remove("UV_PYTHON")
        env.remove("UV_PYTHON_INSTALL_DIR")
        env.remove("UV_PROJECT_ENVIRONMENT")
        self._append_log(f"[System] 執行指令：{program} {' '.join(args)}\n", "#9ca3af")
        self.process.setProcessEnvironment(env)

        self.process.readyReadStandardOutput.connect(self._handle_stdout)
        self.process.readyReadStandardError.connect(self._handle_stderr)
        self.process.finished.connect(self._handle_finished)

        self.process.start(program, args)

    def _send_windows_ctrl_c(self, pid: int):
        """透過獨立 helper 子行程對目標 PID 附加 Console 並發送 CTRL_C_EVENT，避免誤殺控制台視窗"""
        cmd_info = self._resolve_python_command()
        helper_python = cmd_info[0] if cmd_info else sys.executable

        helper_code = (
            "import ctypes, signal, sys; "
            "pid = int(sys.argv[1]); "
            "k32 = ctypes.windll.kernel32; "
            "k32.FreeConsole(); "
            "k32.AttachConsole(pid); "
            "k32.SetConsoleCtrlHandler(None, True); "
            "k32.GenerateConsoleCtrlEvent(0, 0); "
            "k32.FreeConsole()"
        )
        subprocess.run(
            [helper_python, "-c", helper_code, str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

    def stop_server(self):
        """發送 Ctrl+C (SIGINT) 關閉伺服器，讓 FastAPI lifespan 執行清理並安全關閉資料庫"""
        if not self.process or self.process.state() == QProcess.ProcessState.NotRunning:
            self._set_ui_state("stopped")
            return

        self.is_stopping = True
        pid = self.process.processId()
        self._append_log(
            f"\n[System] 正在發送 Ctrl+C 關閉伺服器 (PID: {pid})...\n", "#fbbf24"
        )
        self.stop_btn.setEnabled(False)

        if platform.system() == "Windows" and pid > 0:
            self._send_windows_ctrl_c(pid)
        elif pid > 0:
            import os

            os.kill(pid, signal.SIGINT)
        else:
            self.process.terminate()

    def force_stop_server(self):
        """直接終止整棵伺服器行程樹（應對卡死或無法回應 Ctrl+C 的情況）"""
        if not self.process or self.process.state() == QProcess.ProcessState.NotRunning:
            self._set_ui_state("stopped")
            return

        self.is_stopping = True
        pid = self.process.processId()
        self._append_log(f"\n[System] 正在強制關閉伺服器 (PID: {pid})...\n", "#f87171")
        self.stop_btn.setEnabled(False)
        self.force_stop_btn.setEnabled(False)

        if platform.system() == "Windows" and pid > 0:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            self.process.kill()

    def _handle_stdout(self):
        if not self.process:
            return
        data = bytes(self.process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        self._append_log(data, "#e5e7eb")
        self._detect_server_ready(data)

    def _handle_stderr(self):
        if not self.process:
            return
        data = bytes(self.process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )
        self._detect_server_ready(data)
        if "Uvicorn running on" in data or "Application startup complete" in data:
            self._append_log(data, "#34d399")
        elif "ERROR" in data or "Traceback" in data or "Exception" in data:
            self._append_log(data, "#f87171")
        else:
            self._append_log(data, "#d1d5db")

    def _handle_finished(self, exit_code: int, _exit_status):
        self._append_log(
            f"\n[System] 伺服器已停止（結束代碼：{exit_code}）。\n",
            "#fbbf24" if self.is_stopping else "#f87171",
        )
        self._set_ui_state("stopped")
        self.process = None

    def _open_browser(self, path: str):
        webbrowser.open(f"{self.server_url}{path}")

    def closeEvent(self, event):
        if self.process and self.process.state() != QProcess.ProcessState.NotRunning:
            reply = QMessageBox.question(
                self,
                "確認關閉視窗",
                "伺服器仍在執行中，關閉控制台將會同步停止伺服器。\n確定要關閉嗎？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_server()
                if self.process and not self.process.waitForFinished(4000):
                    self.force_stop_server()
                    if self.process:
                        self.process.waitForFinished(2000)
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

def resource_path(relative_path):
    """取得打包後的暫存路徑，或是開發時的本地路徑"""
    base_path = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_path, relative_path)

if __name__ == "__main__":
    # 1. 設定獨立的 AppUserModelID，強制 Windows 工作列使用自訂圖示
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ezrarag.server.launcher.1")

    # 2. 只保留這一個 QApplication 實例
    app = QApplication(sys.argv)
    
    # 3. 設定全局視窗與工作列圖示（記得把檔名換成你實際的 png 檔名）
    app.setWindowIcon(QIcon(resource_path("app_icon.png")))

    window = ServerControlWindow()

    def _sigint_handler(*_args):
        window.force_stop_server()
        if window.process:
            window.process.waitForFinished(2000)
        app.quit()

    signal.signal(signal.SIGINT, _sigint_handler)

    sig_timer = QTimer()
    sig_timer.start(500)
    sig_timer.timeout.connect(lambda: None)

    window.show()
    sys.exit(app.exec())