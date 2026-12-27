FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Do not inherit the CI worker's instruction set. The production x86 host
# supports AVX2, FMA, F16C and BMI2. It cannot run AVX-512 or AVX-VNNI code.
RUN CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF" \
    pip install --no-cache-dir --no-binary=llama-cpp-python -r requirements.txt

RUN python - <<'PY'
import platform
import re
import llama_cpp as ll
ll.llama_backend_init()
info = ll.llama_print_system_info().decode()
print(info)
if platform.machine() == "x86_64":
    if "AVX2 = 1" not in info or re.search(r"(?:AVX512|AVX_VNNI|AMX)\w* = 1", info):
        raise RuntimeError("Unexpected CPU target for the Qwen service")
ll.llama_backend_free()
PY

COPY app/ ./app/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
