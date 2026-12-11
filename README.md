<<<<<<< HEAD

## API Deployment

Activate the virtual environment and start the FastAPI server:

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Access the API documentation at http://localhost:8000/docs.

Test du workflow CI sur une branche feature.

## DVC Pipeline

DVC is used to version datasets and model artifacts and automate the machine learning pipeline.