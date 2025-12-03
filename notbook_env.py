# image.py
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    # (optional but recommended) system deps & llama.cpp from earlier
    .apt_install("cmake", "curl", "libcurl4-openssl-dev", "git")
    .run_commands(
        "git clone --recursive https://github.com/ggerganov/llama.cpp",
        "cd llama.cpp && mkdir -p build && cd build && cmake .. && make -j",
    )
    .pip_install(
        # your usual libs
        "unsloth",
        "unsloth_zoo",
        "torch",
        "transformers",
        # GGUF conversion deps:
        "gguf",
        "protobuf",
        "sentencepiece",
        "mistral_common",
    )
)

app = modal.App("notebook-images")

# This function exists just so the notebook can reference its image
@app.function(image=image)
def notebook_env():
    pass