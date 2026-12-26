#!/bin/sh
# Запуск демо: sh ~/kaggle-petfinder/serve.sh  →  http://localhost:8080
pkill -f "http.server 8080" 2>/dev/null
cd ~/kaggle-petfinder/docs && exec python3 -m http.server 8080
