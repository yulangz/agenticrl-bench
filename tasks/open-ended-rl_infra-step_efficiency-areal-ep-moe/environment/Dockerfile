# Site-local, offline dependency + model layer. See ../README.md.
ARG EP_BASE=ep-bench-deps:sm103-v1
FROM ${EP_BASE}
USER root
ENV PYTHONPATH=/opt/areal HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY bridge.py /tmp/bridge.py
RUN python /tmp/bridge.py /opt/areal && rm /tmp/bridge.py && \
    (id agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent) && \
    install -d -o agent -g "$(id -gn agent)" /app/submission
COPY app/ /app/
RUN chmod 755 /app && chmod -R a+rX /app && chmod 755 /app/submission
ENTRYPOINT []
CMD ["/bin/bash"]
