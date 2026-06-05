#!/usr/bin/env bash
# POST a PDF to a running nopaddle FastAPI server (see serve_local.sh) and print the JSON.
curl -sS -X POST http://127.0.0.1:8000/parse \
  -F "file=@${1:-mydoc.pdf}"
