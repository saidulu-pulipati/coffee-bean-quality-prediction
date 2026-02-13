param(
    [int]$Port = 8502,
    [string]$PythonPath = "C:/Users/saidu/AppData/Local/Programs/Python/Python312/python.exe",
    [string]$App = "streamlit_app.py"
)

Write-Host "Starting Streamlit server for $App on port $Port using $PythonPath"

$args = "-m streamlit run $App --server.port $Port --server.headless true"

Start-Process -FilePath $PythonPath -ArgumentList $args -WorkingDirectory (Get-Location)
Write-Host "Streamlit process started. Open http://localhost:$Port in your browser."
