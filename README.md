# Project KURAMA

[![KURAMA CI](https://github.com/DameionDismuke/kurama-tails-test/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DameionDismuke/kurama-tails-test/actions/workflows/ci.yml) <br>

### Shinobi Mission Control

A model-independent multi-agent AI system built with Google ADK, Ollama, Gemini and MCP.


![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)

![Google ADK](https://img.shields.io/badge/Google_ADK-4285F4?logo=google&logoColor=white)

![Ollama](https://img.shields.io/badge/Ollama-000000?logo=ollama&logoColor=white) <br>

![MCP](https://img.shields.io/badge/MCP-Enabled-8B5CF6)

![Architecture](https://img.shields.io/badge/Architecture-Multi--Agent-FF8C00)


## Release Management

KURAMA supports container-based continuous delivery using Jenkins, GitHub Actions and Docker.

The release pipeline includes:

- Host and container regression testing
- Versioned Docker artifacts
- Deterministic smoke testing
- Live Ollama inference validation
- Human-in-the-loop release approval
- Git commit verification before promotion
- Archived release manifests
- Previous-image preservation and rollback support

### First Validated Release

- Date: December 31, 2026
- Jenkins build: #6
- Git commit: eccd4d4
- Docker image ID: cec74e0531c6
- Deployment environment: Local Docker Desktop on macOS ARM64
- Release status: Successful