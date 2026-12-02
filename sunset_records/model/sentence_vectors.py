"""Frozen local BGE encoder for the Weibo observation classifier."""
import os
import sys
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent / "assets" / "bge"
SIGHT = re.compile(r"晚霞|霞光|夕阳|日落|落日|火烧云")


class SentenceEncoder:
    def __init__(self, model_path):
        local_deps = HERE / "local_deps"
        if local_deps.is_dir() and str(local_deps) not in sys.path:
            sys.path.insert(0, str(local_deps))
        import torch
        from transformers import BertModel, PreTrainedTokenizerFast

        torch.set_num_threads(min(torch.get_num_threads(), int(os.getenv("WEIBO_ENCODER_THREADS", "4"))))
        self.torch = torch
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(model_path / "tokenizer.json"),
            pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", unk_token="[UNK]",
        )
        self.encoder = BertModel.from_pretrained(model_path, local_files_only=True).eval()

    def sections(self, body):
        """Keep the opening, the ending, and text around the reported sight."""
        if len(body) <= 480:
            return [body]
        portions = {body[:240], body[-240:]}
        locations = list(SIGHT.finditer(body))
        for match in locations[:2] + locations[-2:]:
            portions.add(body[max(0, match.start()-100):match.end()+125])
        return sorted(portions)

    def encode(self, bodies, batch_size=24):
        sections = []
        owners = []
        for owner, body in enumerate(bodies):
            parts = self.sections(body)
            sections.extend(parts)
            owners.extend([owner] * len(parts))
        total = np.zeros((len(bodies), self.encoder.config.hidden_size), dtype=np.float32)
        for start in range(0, len(sections), batch_size):
            batch = sections[start:start+batch_size]
            inputs = self.tokenizer(batch, max_length=512, truncation=True, padding=True, return_tensors="pt")
            with self.torch.inference_mode():
                vectors = self.encoder(**inputs).last_hidden_state[:, 0]
                vectors = self.torch.nn.functional.normalize(vectors, dim=1)
            np.add.at(total, owners[start:start+len(batch)], vectors.numpy())
        return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


@lru_cache(maxsize=1)
def get_encoder():
    return SentenceEncoder(HERE / "encoder")
