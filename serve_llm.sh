#!/usr/bin/env bash
# Starts the local (no-root) Ollama server used by DocuMind.
# Models are stored under the project so nothing is installed system-wide.
set -e
cd "$(dirname "$0")"
export OLLAMA_MODELS="$PWD/.ollama/models"
exec .ollama/bin/ollama serve
