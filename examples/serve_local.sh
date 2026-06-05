#!/usr/bin/env bash
# Run the nopaddle FastAPI server locally with auto-reload on http://127.0.0.1:8000
uvicorn nopaddle.server.main:app --reload
