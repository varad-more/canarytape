# GPU artifact. AWS Lambda CuPy CUDA base image, tag `cuda` (linux/amd64, created 2026-12-04), pinned by digest.
FROM public.ecr.aws/lambda/deep-learning-containers/cupy@sha256:ad7ba3e209640e0b66cc9ab3bd790257fbe49727f456602bbd6f3efaa9541b4c
WORKDIR /var/task
ENV CUPY_CACHE_DIR=/tmp/cupy-cache CUDA_CACHE_PATH=/tmp/cuda-cache
COPY detector.py s3_event.py handler.py ./
CMD ["handler.handler"]
