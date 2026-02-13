@echo off
REM Batch wrapper to start Streamlit with the project's Python
"C:\Users\saidu\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run streamlit_app.py --server.port 8502 --server.headless true
echo Streamlit start command issued.
exit /b 0
