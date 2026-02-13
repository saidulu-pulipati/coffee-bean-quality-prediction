# Running the Streamlit app (local development)

This small helper shows how to start the Streamlit app bundled in this repo.

Files added:

- `run_streamlit_server.ps1` — PowerShell helper to start the app (background-friendly).
- `start_streamlit_server.bat` — Batch wrapper to start the app from Command Prompt.

Run from project root (Windows PowerShell):

```powershell
.\run_streamlit_server.ps1
```

Or from Command Prompt:

```cmd
start_streamlit_server.bat
```

The server starts on port 8502 by default. Open:

```
http://localhost:8502
```

If you want to use a different Python installation, edit the `PythonPath` variable at the top of `run_streamlit_server.ps1` or update the batch file.
