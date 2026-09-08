import time
import modal

app = modal.App("cuhkx-peav-test")

hf_cache = modal.Volume.from_name(
    "cuhkx-hf-cache",
    create_if_missing=True,
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "torchvision",
        "timm",
        "transformers",
        "accelerate",
        "numpy",
        "pillow",
        "hf-xet",
    )
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
)


@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/hf-cache": hf_cache},
    timeout=1800,
    memory=32768,
)
def test_peav():
    import numpy as np
    import torch
    from transformers import AutoProcessor, PeVideoModel

    model_id = "facebook/pe-av-base"

    print("GPU:", torch.cuda.get_device_name(0))

    processor = AutoProcessor.from_pretrained(model_id)

    model = PeVideoModel.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    ).cuda().eval()

    hf_cache.commit()

    # Synthetic 64-frame video.
    # We only care about architecture/VRAM/shape in this first test.
    video = np.random.randint(
        0,
        256,
        size=(64, 336, 336, 3),
        dtype=np.uint8,
    )

    labels = [
        "a person walking",
        "a person sitting down",
        "a person picking up an object",
        "a person waving",
    ]

    video_inputs = processor.video_processor(
        video,
        num_frames=64,
        return_tensors="pt",
    )

    text_inputs = processor.tokenizer(
        labels,
        padding=True,
        return_tensors="pt",
    )

    inputs = {
        **video_inputs,
        **text_inputs,
    }

    for key, value in inputs.items():
        if torch.is_tensor(value):
            inputs[key] = value.cuda()

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print("\n=== INPUT ===")
    print("pixel_values_videos:", inputs["pixel_values_videos"].shape)

    print("\n=== VIDEO ENCODER ===")
    print(
        "video last_hidden_state:",
        outputs.video_outputs.last_hidden_state.shape,
    )
    print(
        "video pooled output:",
        outputs.video_outputs.pooler_output.shape,
    )

    print("\n=== SHARED VIDEO-TEXT SPACE ===")
    print("video_embeds:", outputs.video_embeds.shape)
    print("text_video_embeds:", outputs.text_video_embeds.shape)
    print("video-text logits:", outputs.logits_video_text.shape)

    print("\n=== PERFORMANCE ===")
    print(f"forward time: {elapsed:.3f} sec")
    print(
        "peak allocated VRAM:",
        f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB",
    )
    print(
        "peak reserved VRAM:",
        f"{torch.cuda.max_memory_reserved() / 1024**3:.2f} GiB",
    )


@app.local_entrypoint()
def main():
    test_peav.remote()