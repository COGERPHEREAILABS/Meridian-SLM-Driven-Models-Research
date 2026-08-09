# API Reference

## Base URL
```
http://localhost:5000
```

## Endpoints

### POST /proofread
Proofread text for grammar and clarity.

**Request:**
```json
{
  "text": "The metodology are diferent",
  "task": "proofread",
  "confidence_threshold": 0.5
}
```

**Response:**
```json
{
  "original": "The metodology are diferent",
  "corrected": "The methodology is different",
  "confidence": 0.92,
  "changes": [
    {"original": "metodology", "corrected": "methodology"},
    {"original": "are", "corrected": "is"}
  ]
}
```

### POST /analyze
Detailed analysis of text issues.

**Request:**
```json
{
  "text": "\\documentclass{article}\n\\section{Title}\n\\begin{document}",
  "task": "latex"
}
```

**Response:**
```json
{
  "task": "latex",
  "issues": [
    {"type": "formatting", "location": 0, "message": "Missing closing brace"}
  ],
  "suggestions": ["Add closing \\end{document}"]
}
```

### GET /health
Health check endpoint.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true,
  "version": "1.0.0"
}
```
