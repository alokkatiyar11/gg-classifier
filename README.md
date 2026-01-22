# Galactic Gadgets CNN Classifier (P1)

This project is a proof-of-concept web application that deploys a trained Convolutional Neural Network (CNN) image classifier using **FastAPI**. A user can upload an image through a simple webpage, the backend runs inference using a pre-trained PyTorch CNN model, and the application returns the **top-5 CIFAR-10 class predictions** with confidence scores.

This project builds on the course scaffolding labs:

- **L1:** CNN experimentation and training in PyTorch  
- **L2:** FastAPI web deployment for model inference  
- **P1:** Project infrastructure, testing, coverage, and best practices

## Author

- **Alok Katiyar**  
  Seattle University — ARIN 5360  
  Email: akatiyar@seattleu.edu  
  GitHub: https://github.com/Alok

---

## Features

- CNN image classifier (CIFAR-10 classes)
- FastAPI REST endpoints:
  - `GET /health` – health check / model status
  - `POST /predict` – image upload + inference (top-5 predictions)
  - `GET /` – HTML UI for uploading an image
- Clean project layout using `src/`, `tests/`, and `static/`
- Automated tests (unit + integration)
- Coverage reporting (target ≥ 80%)
- Code quality via Ruff (lint + formatting)

---

## Project Layout

```
gg-classifier/
├── README.md
├── pyproject.toml
├── .gitignore
├── static/
│   └── index_new.html
├── model/
│   └── gg_classifier.pt
├── src/
│   ├── __init__.py
│   ├── main.py
│   └── model.py
└── tests/
    ├── test_model.py
    ├── test_main.py
    └── test_smoke.py   (optional but recommended)
```

---

## Requirements

- Python 3.11+ (recommended)
- `uv` package manager
- Dependencies managed via `pyproject.toml`

---

## Setup

### 1) Install uv
Follow the course instructions. On macOS/Linux it typically looks like:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal after installing.

---

### 2) Create environment + install dependencies

From the project root:

```bash
uv sync
```

---

## Run the Web App

Start the FastAPI server:

```bash
uv run uvicorn src.main:app --reload
```

Server runs at:

- API base URL: http://127.0.0.1:8000  
- Web UI: http://127.0.0.1:8000/

---

## Using the Webpage (UI)

1. Open: http://127.0.0.1:8000/
2. Upload an image (PNG or JPG)
3. Click “Classify”
4. View:
   - predicted class
   - confidence score
   - top-5 predictions

---

## Tests

Run the full test suite:

```bash
uv run pytest
```

---

## Coverage Report

Generate coverage in the terminal:

```bash
uv run pytest --cov=src tests/ --cov-report=term-missing
```

Generate the HTML coverage report:

```bash
uv run pytest --cov=src tests/ --cov-report=html
```

Then open:

```bash
open htmlcov/index.html
```

---

## Linting and Formatting (Ruff)

Run Ruff lint checks:

```bash
uv run ruff check .
```

Run formatting check:

```bash
uv run ruff format --check .
```

Format automatically:

```bash
uv run ruff format .
```

---

## CIFAR-10 Classes

The classifier predicts the following classes:

- plane, car, bird, cat, deer, dog, frog, horse, ship, truck

---

## Notes

- The FastAPI integration tests use `TestClient`, meaning tests run **without requiring the uvicorn server to be running**.
- If you move paths/files, avoid hardcoded relative paths and prefer `Path(__file__)` based paths for portability.

---
## Academic Integrity / Attribution

This project is based on course scaffolding labs (L1 and L2).  
AI assistance (ChatGPT) was used to help generate and refine parts of documentation. All code was reviewed and understood before submission.

