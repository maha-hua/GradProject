# Hugging Face Spaces (Docker) or any server: runs the demo on port 7860.
# Keys come from the environment (Space secrets): DEEPINFRA_API_KEY, optional ANTHROPIC_API_KEY.
FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY code/requirements.txt code/requirements.txt
COPY demo/requirements.txt demo/requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r code/requirements.txt -r demo/requirements.txt
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PYTHONUNBUFFERED=1
# download the two search models once, at build time, so the first question is not slow
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-large-en-v1.5'); CrossEncoder('mixedbread-ai/mxbai-rerank-large-v1')"
COPY --chown=user code code
COPY --chown=user demo demo
EXPOSE 7860
CMD ["python", "demo/server.py", "--port", "7860"]
