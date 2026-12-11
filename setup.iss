[Setup]
AppId={{8F3B9A12-4C6D-4E8A-9B1F-2D3E4F5A6B7C}
AppName=巧新_RAG_QA系統
AppVersion=0.1.0
AppPublisher=NFU_CSIE_MASELAB_318_行動應用與軟體工程實驗室
; 預設安裝在使用者 AppData\Local\Ezra，避開 C:\Program Files 寫入權限問題
DefaultDirName={localappdata}\RAGQA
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
; 直接掃描根目錄所有檔案與子資料夾，並用單一組全局黑名單過濾（自動包含 src, pages, experiments 與根目錄檔案）
Source: "*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs; \
    Excludes: "installer_output,installer_output\*,*.iss,__pycache__,__pycache__\*,.pytest_cache,.pytest_cache\*,.mypy_cache,.mypy_cache\*,.ruff_cache,.ruff_cache\*,.venv,.venv\*,.uv,.uv\*,node_modules,node_modules\*,tmp,tmp\*,.git,.git\*,.github,.github\*,*.pyc,*.pyo,*.pyd,*.class,*.safetensors,*.bin,.DS_Store,.env,.env.*,config.json,tree.txt,chromaDB,chromaDB\*,embedding_models,embedding_models\*,sparse,sparse\*,reranker_models,reranker_models\*,data,data\*"
[Dirs]
Name: "{app}\src\agent\chromaDB"
Name: "{app}\src\agent\data"
Name: "{app}\src\agent\embedding_models"
Name: "{app}\src\agent\reranker_models"
Name: "{app}\src\agent\sparse"

[Icons]
Name: "{group}\巧新 RAG QA系統"; Filename: "{app}\正式版QA問答伺服器啟動器.exe"
Name: "{autodesktop}\巧新 RAG QA系統"; Filename: "{app}\正式版QA問答伺服器啟動器.exe"



[Run]
Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup_env.ps1"""; \
    WorkingDir: "{app}"; \
    StatusMsg: "正在建立 Python 環境與安裝核心套件..."; \
    Flags: waituntilterminated
    
; 1. 建立 Python 虛擬環境並安裝核心套件
//Filename: "powershell.exe"; \
    Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""$python = Join-Path $env:APPDATA 'uv\python\cpython-3.11.16-windows-x86_64-none\python.exe'; & (Join-Path $env:USERPROFILE '.local\bin\uv.exe') sync --python $python --no-dev; exit $LASTEXITCODE"""; \
    WorkingDir: "{app}"; \
    StatusMsg: "正在建立 Python 環境與安裝核心套件..."; \
    Flags: waituntilterminated
  //
[UninstallDelete]
; 解除安裝時一併清理執行期間產生的環境與資料夾
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.python"
Type: filesandordirs; Name: "{app}\src"
Type: filesandordirs; Name: "{app}\tmp"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\install_uv.log"
Type: files; Name: "{app}\config.json"