#!/bin/bash
echo "Installazione delle dipendenze in corso..."
if pip install -r requirements.txt; then
    echo "Tutte le librerie sono state installate con successo!"
else
    echo "Errore durante l'installazione!"
fi
