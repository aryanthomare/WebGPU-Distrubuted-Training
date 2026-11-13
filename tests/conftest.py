import os

if os.environ.get("PYTEST_XDIST_WORKER"):  # parallel run (-n): each worker's torch would otherwise use every core
    os.environ.setdefault("OMP_NUM_THREADS", "2")  # before torch is imported: it also caps the OpenMP pools
