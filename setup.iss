[Setup]
AppId={{8F3B9A12-4C6D-4E8A-9B1F-2D3E4F5A6B7C}
AppName=巧新_RAG_QA系統
AppVersion=0.1.0
AppPublisher=NFU_CSIE_MASELAB_318_行動應用與軟體工程實驗室
; 預設安裝在使用者 AppData\Local\Ezra，避開 C:\Program Files 寫入權限問題
DefaultDirName={localappdata}\Ezra
DefaultGroupName=巧新 RAG QA系統
OutputDir=installer_output
OutputBaseFilename=巧新_RAG_QA系統_Setup_v0.1.0
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Files]
; 1. 根目錄下的必要執行檔、程式碼與依賴清單（直接排除 .venv, .pytest_cache, config.json, .env, tree.txt）
Source: "正式版QA問答伺服器啟動器.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "main.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "server_gui.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "uv.lock"; DestDir: "{app}"; Flags: ignoreversion
Source: "README.md"; DestDir: "{app}"; Flags: ignoreversion

; 2. 打包 src 資料夾，並用 Excludes 排除所有快取、模型權重、向量庫與本地資料
Source: "src\*"; DestDir: "{app}\src"; Flags: ignoreversion recursesubdirs createallsubdirs; \
    Excludes: "__pycache__,__pycache__\*,.pytest_cache,.pytest_cache\*,.mypy_cache,.mypy_cache\*,.ruff_cache,.ruff_cache\*,.venv,.venv\*,.uv,.uv\*,node_modules,node_modules\*,tmp,tmp\*,.git,.git\*,.github,.github\*,*.pyc,*.pyo,*.pyd,*.class,*.safetensors,*.bin,.DS_Store,.env,.env.*,config.json,chromaDB,chromaDB\*,embedding_models,embedding_models\*,sparse,sparse\*,reranker_models,reranker_models\*,data,data\*"


[Dirs]
Name: "{app}\src\agent\chromaDB"
Name: "{app}\src\agent\data"
Name: "{app}\src\agent\embedding_models"
Name: "{app}\src\agent\reranker_models"
Name: "{app}\src\agent\sparse"

[Icons]
Name: "{group}\Ezra RAG"; Filename: "{app}\正式版QA問答伺服器啟動器.exe"
Name: "{autodesktop}\Ezra RAG"; Filename: "{app}\正式版QA問答伺服器啟動器.exe"

[Run]
; 安裝結束前呼叫目標電腦的 uv 執行環境同步
Filename: "uv.exe"; Parameters: "sync --frozen --no-dev"; WorkingDir: "{app}"; StatusMsg: "正在自動建立 Python 環境與安裝 AI 核心套件（約需 3~10 分鐘）..."; Flags: runhidden waituntilterminated

; 安裝完成後自動啟動
Filename: "{app}\正式版QA問答伺服器啟動器.exe"; Description: "立即啟動 Ezra RAG"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; 解除安裝時一併清理執行期間產生的環境與資料夾
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\src\agent\chromaDB"
