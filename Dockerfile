FROM --platform=linux/amd64 pytorch/pytorch AS clinical-ensemble-algorithm-amd64

# Ensures that Python output to stdout/stderr is not buffered
ENV PYTHONUNBUFFERED=1

# Install system dependencies for PyVips (as root)
USER root
RUN apt-get update && apt-get install -y \
    libvips-dev \
    pkg-config \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

COPY --chown=user:user requirements.txt /opt/app/
COPY --chown=user:user model /opt/app/model

# Install Python dependencies
RUN python -m pip install \
    --user \
    --no-cache-dir \
    --no-color \
    --requirement /opt/app/requirements.txt

COPY --chown=user:user inference.py /opt/app/
COPY --chown=user:user mlp_model.py /opt/app/

ENTRYPOINT ["python", "inference.py"]