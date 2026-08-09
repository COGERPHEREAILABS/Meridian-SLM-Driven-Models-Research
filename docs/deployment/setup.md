# Deployment Setup

## Local

```bash
pip install -r requirements.txt
python scripts/deployment/app.py
curl http://localhost:5000/health
```

## Docker

```bash
docker build -t meridian0-1-api .
docker-compose up -d
```

Configure `configs/deployment/default.yaml` for host, port, and model path.
