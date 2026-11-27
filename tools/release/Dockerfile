# syntax=docker/dockerfile:1
FROM nvidia/cuda:13.2.0-devel-ubuntu22.04@sha256:46a7128f65491ae6ed6e3a4ef31fc140a4ca77d5dddb68a4350fea9d53a95c5f AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    gcc-12 g++-12 ninja-build libdeflate0 python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    PATH=/opt/python/cpython-3.12-linux-x86_64-gnu/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONUNBUFFERED=1
RUN /usr/bin/python3 -m pip install --no-cache-dir uv==0.13.10 \
    && set -- 3.12.16 \
    && uv python install --no-bin "$@" \
    && for version in "$@"; do \
        ln -sfn "cpython-$version-linux-x86_64-gnu" "/opt/python/cpython-${version%.*}-linux-x86_64-gnu"; \
    done \
    && mkdir -p /opt/shifter-runtime \
    && cp -a /opt/python/cpython-3.12.16-linux-x86_64-gnu /opt/shifter-runtime/python \
    && /opt/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 -m pip install --no-cache-dir \
        scikit-build-core==1.1.2 cmake==4.4.4 pybind11==3.1.0 \
        auditwheel==6.8.2 patchelf==0.19.3.0 twine==7.0.0

FROM ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb AS runtime
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 binutils \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
ENV UV_PYTHON_INSTALL_DIR=/opt/python PYTHONUNBUFFERED=1
