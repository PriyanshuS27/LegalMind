# Document_Analyzer

 A Streamlit-based document analysis app using LangChain and related NLP tools.

 This repository contains a Streamlit front-end (`main.py`) and supporting code for loading and analyzing documents. It uses a Python virtual environment and common ML/NLP libraries.

 ## Features
- Interactive Streamlit UI for uploading and exploring documents
- Text splitting and processing via LangChain utilities
- Simple agent or pipeline integration (see `agents.py`)

 ## Prerequisites
- Windows, macOS or Linux
- Python 3.10+ (this project was tested with Python 3.13)
- Git (optional, for repo operations)

 Note: Do not commit secrets or API keys. Use environment variables or a local `.env` file (excluded from git).

 ## Quickstart (PowerShell on Windows)

 1. Clone the repo (if you haven't already):

    git clone <your-repo-url>
    cd Document_Analyzer

 2. Create (or repair) and activate the virtual environment

    # Option A: Use the provided helper script (recommended)
    .\scripts\fix_venv.ps1

    # Option B: Manual create and activate
    C:\Path\To\python.exe -m venv venv
    .\venv\Scripts\Activate.ps1

 3. Upgrade pip/tools and install dependencies

    python -m pip install --upgrade pip setuptools wheel
    # If you have a requirements.txt file
    pip install -r requirements.txt

 4. Run the Streamlit app

    streamlit run main.py

 The app should open in your browser at a local URL such as `http://localhost:8501`.

 ## Activation commands (other shells)

- Command Prompt (cmd.exe)

   venv\Scripts\activate.bat

- Git Bash (Windows)

   source venv/Scripts/activate

- macOS / Linux

   source venv/bin/activate

 Deactivate the venv with:

 ```
 deactivate
 ```

 ## Troubleshooting

- ModuleNotFoundError (e.g., `No module named 'streamlit'`):
   - Make sure the venv is activated.
   - Install missing package: `python -m pip install <package>`.

- pip or launcher errors after moving the project:
   - Run `.\scripts\fix_venv.ps1` to recreate the venv and correct launchers.
   - Or recreate manually: remove `venv/`, then `python -m venv venv` and reinstall.

- PowerShell blocks script execution (Activate.ps1 fails):
   - Run: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

 ## Development notes
- Source files:
   - `main.py` — Streamlit application entrypoint
   - `agents.py` — agent logic (if present)
   - `scripts/fix_venv.ps1` — helper to recreate venv

- Recommended gitignore entries:

 ```
 venv/
 .vscode/
 .env
 __pycache__/
 *.pyc
 ```

 ## Running tests
 If you add tests, run them with your chosen test runner (pytest recommended):

 ```
 pip install pytest
 pytest
 ```

 ## Contributing
- Fork the repo, create a feature branch, open a pull request. Keep changes small and focused.
- Add or update tests for new behavior.

 ## License
 Add your preferred license file (e.g., `LICENSE`). If uncertain, consider MIT or Apache-2.0.

 ## Contact
 Open an issue or create a PR if you find bugs or want to contribute features.

 ---

 
