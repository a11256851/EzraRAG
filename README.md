# Ezra

Ezra is a **RAG (Retrieval-Augmented Generation) QA System** designed for intelligent document-based question answering. It leverages Ollama for local LLM inference and Hugging Face for embedding and generation models.

## Prerequisites

Before getting started, ensure you have the following installed on your system:

- **Python 3.11+**
- **uv** (A fast Python package installer and resolver)
- **Ollama** (If running local models)

## Setup

Clone the repository and install the dependencies using `uv`:

```shell
git clone https://github.com/kiol1812-playground/Ezra.git
cd Ezra

# Sync dependencies and create a virtual environment
uv sync
```

## Environment Configuration (Optional)

If you are using Arch Linux (or any system running the Fish shell), you can configure your environment variables using the following commands:

```shell
# Set variables globally and export them
set -Ux HF_TOKEN "your_hugging_face_access_token"
set -Ux OLLAMA_MODEL "the_model_you_want_to_run"
```

Note on Fish Shell Flags:

- `Ux` (Universal & Export): Sets a universal variable that persists across shell restarts and is exported to child processes.

- `gx` (Global & Export): Sets a global variable valid for the current shell session only, but still exported to child processes.

## Usage

### Launching the GUI

To start the main graphical user interface, run:

```shell
uv run python main.py
```

### Running Evaluation Experiments

To execute the evaluation scripts and benchmarks, use:

```shell
uv run python -m experiments.run_eval
```

### Running Analysis

To execute the analysis scripts, use:

```shell
uv run python -m experiments.analysis.analysis[\d]
```

## Development

This project uses pre-commit hooks to maintain code quality and formatting standards.

To set up the git hook scripts and run them against your files:

```shell
# Install the Git hook scripts
uv run pre-commit install

# Run checks against all files manually
uv run pre-commit run --all-files
```

## Application Features and Architecture

The project provides a browser-based document QA interface, a document management page, and a desktop server control panel. The main components work together as follows:

- **Web server (`main.py`)**: Runs the FastAPI application, serves the web pages, accepts document uploads, and streams chat answers.
- **Desktop control panel (`server_gui.py`)**: Starts and stops the server, displays its logs, opens the QA and document management pages, and lets you configure the Ollama model and server network settings.
- **Agent (`src/agent/basic_agent.py`)**: Uses the configured Ollama chat model to answer questions. It also supports image captioning and multimodal answers when relevant page images are retrieved.
- **Parser (`src/agent/parser.py`)**: Processes PDFs, including OCR, table structure extraction, and visual content capture. It produces Markdown with image descriptions and preserves page images for later visual question answering.
- **Chunkers (`src/agent/chunkers.py`)**: Splits text into retrieval chunks while preserving section headings and page-image metadata. A separate school-rules chunker can extract article and date metadata.
- **Storage and retrieval (`src/agent/storage.py`)**: Stores document chunks in a persistent Chroma vector database and a BM25 keyword index. Retrieval combines dense and keyword results and, by default, reranks candidates with a BGE reranker.

### Starting the Server and Control Panel

`main.py` starts the web server directly; it does not open the desktop control panel. To use the desktop control panel instead, run:

```shell
uv run python server_gui.py
```

In the control panel, choose **啟動伺服器** to start the backend, then use **開啟問答網頁** or **開啟文件管理** to open the corresponding pages. The panel can query installed Ollama models with `ollama list`. After changing settings while the server is running, restart the server to apply them.

### Windows Executable Launcher

`Ezra_Server_Launcher.exe` is the Windows desktop launcher packaged from `server_gui.py` with PyInstaller. It provides the same control-panel functions as running `uv run python server_gui.py`. To update the launcher from the repository root on Windows, first close any running copy of the executable, then run:

```powershell
uv sync --dev
uv run --no-project --with PyQt6 --with pyinstaller --with pillow pyinstaller --noconfirm --onefile --windowed --icon="app_icon.ico" --add-data "app_icon.png;." --distpath "." --name "正式版QA問答伺服器啟動器" server_gui.py
```

The build replaces `Ezra_Server_Launcher.exe` in the project root. PyInstaller builds for the operating system on which it runs, so create the Windows executable on Windows. After confirming the build succeeded, remove its temporary build folders and generated spec files with:

```powershell
Remove-Item -Path "build", "dist", "*.spec" -Recurse -Force -ErrorAction SilentlyContinue
```

Run the cleanup command from the project root. It removes the generated `build` and `dist` folders and root-level `.spec` files; it does not remove `Ezra_Server_Launcher.exe`.

The launcher does not bundle the Ezra backend or its Python environment. Place `Ezra_Server_Launcher.exe` in the project root, alongside `main.py`, `src/`, and `pages/`. It starts the backend with `.venv\Scripts\python.exe` when available, or with `uv` from `PATH`; if neither is available, the server cannot be started. Ollama must be installed and running for model inference. The launcher reads and saves its settings in the `config.json` beside the executable.

The default server address is `http://127.0.0.1:9000`. The control panel saves settings to the project-root `config.json`:

```json
{
  "model": "gemma3:4b",
  "server_ips": ["127.0.0.1"],
  "server_port": 9000
}
```

`server_ips` accepts one or more local IPv4 or IPv6 addresses. Use `0.0.0.0` to listen on all IPv4 interfaces; only expose the service to trusted networks. The port must be between 1024 and 65535. The current agent reads the model name from `config.json` (default: `gemma3:4b`); `OLLAMA_BASE_URL` can optionally specify a non-default Ollama server URL. The `OLLAMA_MODEL` variable mentioned in the earlier environment section does not override this agent's configured model.

### Document Processing and Question Answering

- Upload PDF, Markdown, or plain-text documents through the document management page. PDFs are converted to Markdown and processed with OCR for Traditional Chinese and English, table extraction, and visual image descriptions. Text and Markdown files are read as UTF-8.
- The default upload workflow splits the extracted text into chunks (approximately 800 characters with 100-character overlap), retaining section headings and linking relevant PDF page images to their chunks.
- For each question, the system combines semantic retrieval using `intfloat/multilingual-e5-large` with BM25 keyword retrieval using Jieba tokenization. It merges the results and, by default, reranks candidates with `BAAI/bge-reranker-v2-m3`.
- If retrieved chunks point to a relevant PDF page, the answer can include that page's full-page image and up to two cropped images as additional visual context.
- Uploaded originals and parsed Markdown are kept under `src/agent/data/raw_files/` and `src/agent/data/parsed_md/`. Extracted page images are stored under `src/agent/data/page_images/`; Chroma and BM25 indexes are stored under `src/agent/chromaDB/` and `src/agent/sparse/`. These persistent directories are managed by the application and should not be removed while you need to retain the knowledge base.
- Temporary processing files are stored under `tmp/`; expired files are cleaned periodically, and temporary uploads are cleared when the server shuts down.

### Web Pages and API

The server provides these pages:

| Path               | Purpose                          |
| ------------------ | -------------------------------- |
| `/`                | Document question-answering page |
| `/File_Management` | document management page         |

The main API endpoints are:

| Method and path                                     | Purpose                                                                                                                                 |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `POST /api/store`                                   | Upload and index one or more files as multipart form data (`files`)                                                                     |
| `GET /api/documents`                                | List stored documents; optionally filter with `keyword` or request a document's details with `filename`                                 |
| `GET /api/documents/{filename}/raw`                 | Retrieve the stored original file                                                                                                       |
| `GET /api/documents/{filename}/images/{image_name}` | Retrieve a captured PDF page or crop image                                                                                              |
| `DELETE /api/documents/{filename}`                  | Delete a document, its indexes, and its related stored files                                                                            |
| `POST /api/delete`                                  | Compatibility endpoint for deleting a document with a JSON `filename`                                                                   |
| `POST /api/clear`                                   | Clear the indexes and stored document files                                                                                             |
| `GET /api/chat`                                     | Stream an answer for the required `question`; optionally pass `thread_id` and repeat `sources` to limit retrieval to selected filenames |

`POST /api/clear` removes both indexes and stored originals, Markdown, and page images. Use it with care.
