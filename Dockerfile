FROM python:3.11-slim

RUN useradd -m -u 1000 sandboxuser
WORKDIR /workspace

RUN pip install --no-cache-dir pytest==8.3.2 pydantic==2.8.2

RUN chown -R sandboxuser:sandboxuser /workspace
USER sandboxuser

CMD ["sleep", "infinity"]
