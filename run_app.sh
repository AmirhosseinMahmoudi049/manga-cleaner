#!/usr/bin/env bash

# Manga & Manhwa Auto-Cleaner Launcher Script
PORT=8501
URL="http://localhost:$PORT"

# Check if Streamlit is already running on the port
if ! fuser $PORT/tcp >/dev/null 2>&1; then
    echo "Starting Manga Cleaner Streamlit server..."
    /home/amirhossein/.manga_cleaner_env/bin/streamlit run /home/amirhossein/manga_cleaner_app/app.py \
        --server.port $PORT \
        --server.headless true \
        --browser.serverAddress localhost >/dev/null 2>&1 &
    
    # Wait until server responds
    for i in {1..30}; do
        if curl -sI "$URL" >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
fi

# Open in default browser
if which xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
elif which google-chrome >/dev/null 2>&1; then
    google-chrome "$URL" >/dev/null 2>&1 &
fi
