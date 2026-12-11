FROM python:3.12-slim
RUN addgroup --system ordin && adduser --system --ingroup ordin ordin
WORKDIR /app
COPY requirements.txt /app/requirements.txt
COPY worker.py /app/worker.py
RUN chown -R ordin:ordin /app /data 2>/dev/null || true
USER ordin
EXPOSE 8781
CMD ["python", "/app/worker.py"]
