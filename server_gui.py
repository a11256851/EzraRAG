import os
import platform
import re
import signal
import subprocess
import sys
import webbrowser
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class ProcessReaderThread(QThread):
    """背景執行緒：即時讀取子進程的 stdout / stderr 並傳回主視窗"""

    output_received = pyqtSignal(str)
    process_finished = pyqtSignal(int)

    def __init__(self, process: subprocess.Popen):
        super().__init__()
        self.process = process

    def run(self):
        if self.process.stdout:
            for line in iter(self.process.stdout.readline, ""):
                if not line:
                    break
                self.output_received.emit(line)
        return_code = self.process.wait()
        self.process_finished.emit(return_code)


class ServerControlWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        if getattr(sys, "frozen", False):
            self.project_dir = Path(sys.executable).resolve().parent
        else:
            self.project_dir = Path(__file__).resolve().parent

        self.process: subprocess.Popen | None = None
        self.reader_thread: ProcessReaderThread | None = None
        self.is_stopping = False
        self.server_url = "http://127.0.0.1:9000"

        self.setWindowTitle("AI 知識庫系統 - FastAPI 伺服器控制台")
        self.resize(880, 540)
        self.setMinimumSize(720, 440)

        self._init_ui()
        self._apply_styles()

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

        self.open_chat_btn = QPushButton("開啟問答網頁")
        self.open_chat_btn.setObjectName("LinkBtn")
        self.open_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_chat_btn.setEnabled(False)
        self.open_chat_btn.clicked.connect(lambda: self._open_browser("/"))

        self.open_editor_btn = QPushButton("開啟文件管理")
        self.open_editor_btn.setObjectName("LinkBtn")
        self.open_editor_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_editor_btn.setEnabled(False)
        self.open_editor_btn.clicked.connect(lambda: self._open_browser("/File_Management"))

        control_layout.addWidget(self.start_btn)
        control_layout.addWidget(self.stop_btn)
        control_layout.addWidget(self.force_stop_btn)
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
            QLabel#StatusStopping {
                background-color: #ffedd5;
                color: #9a3412;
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
        """state: 'stopped' | 'starting' | 'running' | 'stopping'"""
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
        elif state == "stopping":
            self.status_badge.setText("● 正在關閉中...")
            self.status_badge.setObjectName("StatusStopping")
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
            self.force_stop_btn.setEnabled(True)
            self.open_chat_btn.setEnabled(False)
            self.open_editor_btn.setEnabled(False)

        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _detect_server_ready(self, text: str):
        match = re.search(r"Uvicorn running on (https?://[^\s]+)", text)
        if match:
            url = match.group(1).rstrip("/")
            self.server_url = url.replace("://0.0.0.0:", "://127.0.0.1:")
            self._set_ui_state("running")
        elif "Application startup complete" in text:
            self._set_ui_state("running")

    def _get_python_executable(self) -> str | None:
        if not getattr(sys, "frozen", False):
            return sys.executable

        venv_python = (
            self.project_dir / ".venv" / "Scripts" / "python.exe"
            if platform.system() == "Windows"
            else self.project_dir / ".venv" / "bin" / "python"
        )
        if venv_python.exists():
            return str(venv_python)
        return None

    def _get_python_command(self) -> list[str]:
        py_exe = self._get_python_executable()
        if py_exe:
            return [py_exe, "main.py"]
        return ["uv", "run", "python", "main.py"]

    def start_server(self):
        if self.process and self.process.poll() is None:
            return

        main_file = self.project_dir / "main.py"
        if not main_file.exists():
            QMessageBox.critical(self, "找不到檔案", f"在目錄下找不到 main.py：\n{main_file}")
            return

        self.is_stopping = False
        self._set_ui_state("starting")
        self._append_log("\n[System] 正在啟動伺服器...\n", "#60a5fa")

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        creationflags = 0
        if platform.system() == "Windows":
            creationflags = subprocess.CREATE_NO_WINDOW

        try:
            cmd = self._get_python_command()
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.project_dir),
                env=env,
                stdin=subprocess.DEVNULL,  # 明確隔離 stdin，徹底避免 [WinError 6] 控制代碼無效
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
            )
        except Exception as e:
            self._append_log(f"[System] 啟動失敗：{e}\n", "#f87171")
            self._set_ui_state("stopped")
            return

        self.reader_thread = ProcessReaderThread(self.process)
        self.reader_thread.output_received.connect(self._handle_output)
        self.reader_thread.process_finished.connect(self._handle_finished)
        self.reader_thread.start()

    def stop_server(self):
        """透過獨立子程序發送 Ctrl+C，不污染 GUI 主進程的控制代碼"""
        if not self.process or self.process.poll() is not None:
            self._set_ui_state("stopped")
            return

        self.is_stopping = True
        pid = self.process.pid
        self._set_ui_state("stopping")
        self._append_log(
            f"\n[System] 已發送中斷信號 (Ctrl+C)，等待伺服器優雅關閉 (PID: {pid})...\n",
            "#fbbf24",
        )

        if platform.system() == "Windows":
            py_exe = self._get_python_executable() or "python"
            helper_code = (
                "import ctypes, sys; "
                "k = ctypes.windll.kernel32; "
                "k.SetConsoleCtrlHandler(None, True); "
                "k.FreeConsole(); "
                "k.AttachConsole(int(sys.argv[1])) and k.GenerateConsoleCtrlEvent(0, 0)"
            )
            try:
                subprocess.run(
                    [py_exe, "-c", helper_code, str(pid)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=3,
                )
            except Exception as e:
                self._append_log(
                    f"[System] 發送中斷信號失敗：{e}，請點擊「強制關閉」。\n",
                    "#f87171",
                )
        else:
            try:
                os.kill(pid, signal.SIGINT)
            except OSError as e:
                self._append_log(f"[System] 發送中斷信號失敗：{e}，請使用「強制關閉」。\n", "#f87171")

    def force_stop_server(self):
        """直接強制終止伺服器進程樹"""
        if not self.process or self.process.poll() is not None:
            self._set_ui_state("stopped")
            return

        self.is_stopping = True
        pid = self.process.pid
        self._append_log(f"\n[System] 正在強制終止伺服器進程 (PID: {pid})...\n", "#f87171")
        self.stop_btn.setEnabled(False)
        self.force_stop_btn.setEnabled(False)

        if platform.system() == "Windows":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            self.process.kill()

    def _handle_output(self, data: str):
        self._detect_server_ready(data)
        if "Uvicorn running on" in data or "Application startup complete" in data:
            self._append_log(data, "#34d399")
        elif "ERROR" in data or "Traceback" in data or "Exception" in data:
            self._append_log(data, "#f87171")
        else:
            self._append_log(data, "#e5e7eb")

    def _handle_finished(self, exit_code: int):
        self._append_log(
            f"\n[System] 伺服器已停止（結束代碼：{exit_code}）。\n",
            "#fbbf24" if self.is_stopping else "#f87171",
        )
        self._set_ui_state("stopped")
        self.process = None

    def _open_browser(self, path: str):
        webbrowser.open(f"{self.server_url}{path}")

    def closeEvent(self, event):
        if self.process and self.process.poll() is None:
            reply = QMessageBox.question(
                self,
                "確認關閉視窗",
                "伺服器仍在執行中，關閉控制台將會同步停止伺服器。\n確定要關閉嗎？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.stop_server()
                try:
                    if self.process:
                        self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.force_stop_server()
                if self.reader_thread:
                    self.reader_thread.wait(1000)
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ServerControlWindow()

    def _sigint_handler(*_args):
        window.stop_server()
        if window.process:
            try:
                window.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                window.force_stop_server()
        app.quit()

    signal.signal(signal.SIGINT, _sigint_handler)

    sig_timer = QTimer()
    sig_timer.start(500)
    sig_timer.timeout.connect(lambda: None)

    window.show()
    sys.exit(app.exec())