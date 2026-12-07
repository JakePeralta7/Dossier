FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
WORKDIR /training
COPY training/pyproject.toml ./pyproject.toml
RUN pip install --no-cache-dir -e .
COPY training ./
CMD ["python", "-m", "dossier_training.run"]
