@echo off
echo Installazione delle dipendenze in corso...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo Errore durante l'installazione!
) else (
    echo Tutte le librerie sono state installate con successo!
)
pause
