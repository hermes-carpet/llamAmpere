# syntax=docker/dockerfile:1
#
# Slimmed llamAmpere (Ampere-optimized llama.cpp fork) — Linux x86_64, sm_86 only.
#
# Multi-stage:
#   build   -> nvidia/cuda devel (nvcc + headers) compiles llama-server /
#              llama-bench with sm_86 SASS only, then strips debug symbols.
#   runtime -> nvidia/cuda runtime base (libcudart / libcublas / libcublasLt)
#              + the built binaries and libs. Far smaller than the devel base.
#
# The GPU driver (libcuda.so.1) is NOT bundled — nvidia-container-toolkit
# injects the host driver at runtime. Run with:  docker run --gpus all <image>
# Host needs: NVIDIA driver >= 550 (CUDA 12.8) + nvidia-container-toolkit.

ARG CUDA_VERSION=12.8.2

# ===== Stage 1: build =====
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates cmake ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
# Shallow-clone the Ampere fork (.gitmodules is empty — no submodules).
ARG LLAMAMPERE_REF=main
RUN git clone --depth 1 --branch "${LLAMAMPERE_REF}" \
        https://github.com/JakeATX/llamAmpere.git .

# Same CMake flags as the proven binary build; sm_86 SASS only.
RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_RPATH='$ORIGIN:$ORIGIN/lib' \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_NCCL=OFF \
        -DGGML_NATIVE=OFF \
        -DCMAKE_CUDA_ARCHITECTURES=86-real \
        -DGGML_CUDA_CCCL_VERSION=v3.4.3 \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build -j 4 --target llama-server llama-bench

# Strip debug symbols (libggml-cuda.so is ~224 MB unstripped).
RUN find build/bin -name 'lib*.so*' -type f -exec strip --strip-unneeded {} + 2>/dev/null || true

# ===== Stage 2: slim runtime =====
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Runtime deps the server/bench may link (curl for URL model fetch, zlib, CA certs).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libcurl4 zlib1g ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Built binaries + shared libs. The runtime base provides libcudart / libcublas /
# libcublasLt; /usr/local/lib is in the default ld.so.conf, so ldconfig makes the
# copied libs resolvable.
COPY --from=build /src/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=build /src/build/bin/llama-bench  /usr/local/bin/llama-bench
COPY --from=build /src/build/bin/lib*.so*     /usr/local/lib/
RUN echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/00-cuda.conf && ldconfig

# Sanity: fail if any NEEDED lib is unresolvable. libcuda.so.1 is the host GPU
# driver, injected by nvidia-container-toolkit at runtime — expected absent here.
RUN missing=$(ldd /usr/local/bin/llama-server 2>&1 | grep "not found" | grep -v "libcuda.so.1" || true); \
    if [ -n "$missing" ]; then echo "ERROR: unresolved libs:"; echo "$missing"; exit 1; \
    else echo "OK: all llama-server NEEDED libs resolved (driver injected at runtime)"; fi

# Both tools are in PATH. Default shows server usage; override e.g.:
#   docker run --gpus all -v "$PWD/models:/models" <image> llama-server -m /models/m.gguf
#   docker run --gpus all <image> llama-bench -m /models/m.gguf
CMD ["llama-server", "--help"]