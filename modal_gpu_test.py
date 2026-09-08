import subprocess
import modal

app = modal.App("cuhkx-gpu-test")


@app.function(
    gpu="A100-80GB",
    timeout=600,
)
def gpu_test():
    return subprocess.check_output(["nvidia-smi"]).decode()


@app.local_entrypoint()
def main():
    print(gpu_test.remote())