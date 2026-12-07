Name: Ananya Manoj and Sathyasai Singaraju 
Project: Physical AI kDB

## Setup

uv sync
cp kdb.toml.example kdb.toml          # set base_url, model, context; keep API keys in env vars only
uv run kdb lake init --team team-7    # lake, core + VLA classes, table bindings
uv run okf-seed kdb                   # robotics / datasets / vla-datasets terms + highlights

Papers are stored as `kdb/papers`, with the annotated pages in the annotated folder.

## Model

- Server: [Ollama at http://localhost:11434/v1]
- Model: [gemma4:12b-it-qat]
- Context: 32768
- The server settings are read from `kdb.toml`, so the code runs unchanged against any OpenAI-compatible server.

## Running the project

### Ingest

uv run kdb ingest kdb/papers/<arxiv-id>.pdf

Order used: dataset papers first (2308.12952, 2310.08864, 2403.12945), then the other library papers. LIBERO-Plus (2510.13626) is ingested last, for Submission 2 only.

### Check

'''bash
uv run okf-validate kdb
uv run okf-ground kdb


### Files for kdb Papers

As the files were too large, please view them them in this GDrive folder

https://drive.google.com/drive/folders/15oHsRzOrkPULp1Sy9yD4eCQohJCqCCmI 

Addtionally documents and files are also found in this folder

https://drive.google.com/drive/folders/1GqD0dsewc6a0XyaQR2sAt0HlXRXVmFyr
uv run python peek.py   # row counts and sample rows from the lake
'''
