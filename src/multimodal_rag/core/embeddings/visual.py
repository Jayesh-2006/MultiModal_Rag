from functools import cached_property

from ..models import Embedding, EmbeddingProfile


class VisualEncoder:
    model_id = "vidore/colSmol-500M"

    @cached_property
    def checkpoint(self):
        from huggingface_hub import snapshot_download
        from pathlib import Path
        path = Path(snapshot_download(self.model_id))
        return path, path.name

    @cached_property
    def model(self):
        import torch
        from colpali_engine.models import ColIdefics3
        if not torch.cuda.is_available():
            raise RuntimeError("Visual encoding requires CUDA GPU passthrough")
        return ColIdefics3.from_pretrained(str(self.checkpoint[0]),
                    torch_dtype=torch.float16, device_map="cuda:0", attn_implementation="eager").eval()

    @cached_property
    def processor(self):
        from colpali_engine.models import ColIdefics3Processor
        processor = ColIdefics3Processor.from_pretrained(str(self.checkpoint[0]))
        processor.query_prefix = "Query: "
        processor.visual_prompt_prefix = "<|im_start|>User: Describe the image.<image><end_of_utterance>"
        return processor

    def _encode(self, batch) -> Embedding:
        import torch
        batch = batch.to(self.model.device)
        with torch.inference_mode():
            output = self.model(**batch)[0]
        output = output[batch["attention_mask"][0].bool()]
        profile = EmbeddingProfile(self.model_id, self.checkpoint[1], "visual", output.shape[-1],
                                  {"dtype": "float16", "processor": "colpali-engine-0.3.13", "attention": "eager",
                                   "query_prefix": "Query: ", "query_augmentation": 10,
                                   "query_trailing_newline": True,
                                   "image_prompt": self.processor.visual_prompt_prefix})
        return Embedding(profile, output.float().cpu().tolist())

    def document(self, image) -> Embedding:
        return self._encode(self.processor.process_images([image.convert("RGB")]))

    def query(self, text: str) -> Embedding:
        suffix = self.processor.query_augmentation_token * 10 + "\n"
        return self._encode(self.processor.process_queries([text], suffix=suffix))
