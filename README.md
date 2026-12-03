# Run the Bent Monopole Project

Open PowerShell in the project folder, then run:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate it
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Start the application
streamlit run app.py
```

If PowerShell blocks virtual-environment activation, run this once in the same terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment and start the application:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```
