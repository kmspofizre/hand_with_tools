FROM ghcr.io/shad-ros2/tasks@sha256:604b85d31cfa14366b7f4c81a6cd08110b37cfe4f3c9804f7dd14be3860b929d
USER root
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=3 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp TC_FAKE_BUS=1
RUN apt-get -o Acquire::Retries=2 update && apt-get install -y --no-install-recommends \
    libosmesa6 libglfw3 python3-venv python3-pil && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/hand
ENV PATH="/opt/hand/bin:${PATH}"
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && \
    python -c "import mujoco;print(mujoco.__version__)"
# Keep the Jazzy interpreter and its binary ROS packages on the system NumPy.
# washclear.py compiles a C++17 shared library in /tmp for each run.
RUN apt-get -o Acquire::Retries=2 update && apt-get install -y --no-install-recommends \
    g++ && rm -rf /var/lib/apt/lists/* && /usr/bin/python3 -m venv /opt/physics
COPY docker/requirements-physics.txt /tmp/requirements-physics.txt
RUN /opt/physics/bin/python -m pip install --no-cache-dir --only-binary=:all: \
    -r /tmp/requirements-physics.txt && \
    /opt/physics/bin/python -c "import mujoco, numpy, trimesh, manifold3d"
WORKDIR /workspace
COPY --chown=1000:1000 . /workspace/
EXPOSE 8080
USER 1000:1000
ENTRYPOINT ["/bin/bash","/workspace/docker/start.sh"]
CMD ["python", "-m", "hand.server"]
