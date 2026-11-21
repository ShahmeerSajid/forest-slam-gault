# LoGG3D-Net fine-tuning image: PyTorch 2.7 + CUDA 12.8 + TorchSparse 1.4.0 built for Blackwell (sm_120).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="12.0" \
    FORCE_CUDA=1 \
    MAX_JOBS=8 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-pip git build-essential ninja-build \
        libsparsehash-dev libgl1 libglib2.0-0 libgomp1 openmpi-bin libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv
RUN uv pip install --system torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
RUN uv pip install --system "numpy<2" pandas open3d torchpack tqdm tensorboard scipy pyyaml easydict

# TorchSparse 1.4.0 predates this PyTorch; build from source without isolation so it sees the installed torch.
RUN git clone --branch v1.4.0 --depth 1 https://github.com/mit-han-lab/torchsparse.git /tmp/torchsparse \
    && cd /tmp/torchsparse \
    && sed -i 's/-std=c++14/-std=c++17/g' setup.py \
    && sed -i 's/data_ptr<long>/data_ptr<int64_t>/g; s/long \*out/int64_t *out/; s/long int \*out/int64_t *out/' \
           torchsparse/backend/hash/hash_cpu.cpp torchsparse/backend/others/query_cpu.cpp \
    && find torchsparse -name '*.cu' | xargs sed -i -E 's/([A-Za-z_]+)\.type\(\), "/\1.scalar_type(), "/' \
    && pip install --no-build-isolation . \
    && rm -rf /tmp/torchsparse

# Open3D runtime libraries (headless).
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 libxext6 libusb-1.0-0 python-is-python3 && rm -rf /var/lib/apt/lists/*

RUN uv pip install --system matplotlib scikit-learn mpi4py rosbags

# NCCL hangs creating a communicator for a single RTX 50-series GPU in this container, and one GPU needs no NCCL.
# torchpack hard-codes 'nccl'; make the backend selectable and default to gloo. Set TORCHPACK_BACKEND=nccl for multi-GPU.
RUN sed -i "s/def init(backend: int = 'nccl',/def init(backend: str = os.environ.get('TORCHPACK_BACKEND', 'gloo'),/" \
        /usr/local/lib/python3.10/dist-packages/torchpack/distributed/context.py
ENV TORCHPACK_BACKEND=gloo
# Data loader workers fork; the libfabric EFA provider bundled with OpenMPI aborts on fork() without this.
ENV RDMAV_FORK_SAFE=1 FI_EFA_FORK_SAFE=1

WORKDIR /work/Baselines
