import os
from threading import Lock

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from transformers import AutoConfig, AutoModel, AutoProcessor


def create_app():
    model_id = os.environ.get("MODEL", "tencent/WeMM-Embedding-Omni-3B")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    is_moe = "WeMMEmbeddingOmniMoeModel" in (config.architectures or [])
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id,
        config=config,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto" if is_moe else None,
    ).eval()
    if not is_moe:
        model.to("cuda")

    app = FastAPI()
    lock = Lock()

    @app.post("/embed")
    def embed(
        text: str = Form(""),
        image: UploadFile | None = File(None),
        audio: UploadFile | None = File(None),
        video: UploadFile | None = File(None),
        use_audio_in_video: bool = Form(False),
        dimensions: int | None = Form(None, gt=0),
    ):
        if not (text or image or audio or video):
            raise HTTPException(422, "Supply text or media.")
        with lock, torch.inference_mode():
            uploads = {"image": image, "audio": audio, "video": video}
            media = {}
            for key, upload in uploads.items():
                if upload is not None:
                    if upload.size is not None and upload.size > 100 * 1024**2:
                        raise HTTPException(413, "Media exceeds the 100 MiB limit.")
                    data = upload.file.read(100 * 1024**2 + 1)
                    if len(data) > 100 * 1024**2:
                        raise HTTPException(413, "Media exceeds the 100 MiB limit.")
                    media[key] = data
            try:
                inputs = processor(text=text, use_audio_in_video=use_audio_in_video, **media)
                inputs = {key: value.to(model.device) for key, value in inputs.items()}
                embedding = model(**inputs, dimension=dimensions).embeddings
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            return {"embedding": embedding[0].float().cpu().tolist()}

    return app
