# AGENTS.md — RinKaname/predictive-coding-titanic-dataset

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- Ensure __pycache__ and compiled Python bytecode (.pyc) are tracked in .gitignore and never committed to the repository.
- The repository uses a local ground truth dataset (ground_truth.csv) and a central evaluation script (evaluate_all.py) to validate and compare all model architectures' true test accuracies offline.
- The user prefers exploratory coding, model tuning, and trial-and-error experimentation to be conducted in Python scripts (.py files) and for the AI to update related markdown reports. The user handles Jupyter Notebook uploads and updates themselves.

## Architecture & Project Notes

- The repository focuses on exploratory machine learning experiments for the Titanic dataset, involving standard ML models and custom alternative architectures like the Predictive Coding Network (PCN) and Forward-Forward Algorithm (FFA).
- Avoid asking the user questions that can be derived directly from exploring the codebase (e.g., file locations or logic placement).
