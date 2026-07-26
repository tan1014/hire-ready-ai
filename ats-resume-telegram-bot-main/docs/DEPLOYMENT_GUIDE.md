# 🐳 Production Deployment Guide (Docker & Compose)

Deploy the system using containerization via Docker and Docker Compose.

---

## 1. Single Command Container Launch
Build and run both the FastAPI API container and Gradio UI container:
```bash
docker-compose up --build -d
```

---

## 2. Docker Services Overview
- **API Backend Service**: Exposed on port `8000`. Runs Uvicorn with FastAPI.
- **Gradio UI Service**: Exposed on port `7860`. Interactive frontend dashboard.

---

## 3. GPU Acceleration in Docker
Ensure `nvidia-container-toolkit` is installed on the host. In `docker-compose.yml`, GPU access is enabled via:
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all
          capabilities: [gpu]
```
