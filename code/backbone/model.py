"""Full language-backbone SFT with a learned ESM-IF1 prefix projection."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2ForCausalLM, Qwen3_5ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast


def chunked_response_loss(model, hidden, labels):
    shifted = labels[:, 1:].reshape(-1)
    valid = shifted != -100
    targets = shifted[valid]
    states = hidden[:, :-1].reshape(-1, hidden.shape[-1])[valid]
    if not targets.numel():
        raise ValueError("No supervised response tokens")
    size = getattr(model.config, "loss_chunk_size", 128)
    if size <= 0:
        raise ValueError("loss_chunk_size must be positive")
    chunks = (targets.numel() + size - 1) // size
    # ZeRO-3 gathers lm_head parameters on every invocation, including backward
    # recomputation. Different response lengths MUST NOT cause different numbers
    # of head invocations across ranks. Dummy ignored tokens synchronize calls
    # without changing the local response-token mean loss.
    if torch.distributed.is_initialized():
        count = torch.tensor(chunks, device=hidden.device)
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
        chunks = int(count.item())
    padding = chunks * size - targets.numel()
    states = F.pad(states, (0, 0, 0, padding))
    padded_targets = F.pad(targets, (0, padding), value=-100)

    def loss_chunk(h, y):
        return F.cross_entropy(model.lm_head(h).float(), y, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, chunks * size, size):
        h, y = states[start:start + size], padded_targets[start:start + size]
        part = checkpoint(loss_chunk, h, y, use_reentrant=False) if model.training else loss_chunk(h, y)
        total = total + part
    return total / targets.numel()


class TextOnlyChunkedLoss:
    """No protein modules: shared response-only loss for both QM9 backbones."""
    accepts_loss_kwargs = False

    def forward(self, input_ids=None, attention_mask=None, labels=None, inputs_embeds=None, **kwargs):
        if labels is None:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask,
                                   inputs_embeds=inputs_embeds, **kwargs)
        hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds,
                            attention_mask=attention_mask, use_cache=False).last_hidden_state
        return CausalLMOutputWithPast(loss=chunked_response_loss(self, hidden, labels))


class TextQwen2(TextOnlyChunkedLoss, Qwen2ForCausalLM):
    pass


class TextQwen35(TextOnlyChunkedLoss, Qwen3_5ForCausalLM):
    pass


def text_model_class(config):
    if config.model_type == "qwen2":
        return TextQwen2
    if config.model_type == "qwen3_5_text":
        return TextQwen35
    raise ValueError(f"Unsupported QM9 backbone: {config.model_type}")


class ProteinQwen35(Qwen3_5ForCausalLM):
    # Trainer performs ordinary micro-batch loss normalization.
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.protein_projector = nn.Sequential(
            nn.Linear(getattr(config, "protein_dim", 512), config.hidden_size),
            nn.GELU(), nn.Linear(config.hidden_size, config.hidden_size), nn.Tanh())
        self.protein_projector.apply(self._init_weights)

    def conditioned_embeddings(self, input_ids, protein_embedding, protein_lengths):
        text = self.get_input_embeddings()(input_ids)
        projected = self.protein_projector(protein_embedding.to(text.dtype))
        # The collator has already reserved exactly L prefix positions per sample.
        # No masked padding is inserted between the protein and text.
        return torch.stack([torch.cat((projected[i, :int(length)], text[i, int(length):]), dim=0)
                            for i, length in enumerate(protein_lengths)])

    def forward(self, input_ids=None, attention_mask=None, labels=None,
                protein_embedding=None, protein_lengths=None, inputs_embeds=None, **kwargs):
        if protein_embedding is not None:
            if inputs_embeds is not None or protein_lengths is None:
                raise ValueError("Provide input_ids + protein_embedding + protein_lengths")
            inputs_embeds = self.conditioned_embeddings(input_ids, protein_embedding, protein_lengths)
            input_ids = None
        if labels is None:
            return super().forward(input_ids=input_ids, inputs_embeds=inputs_embeds,
                                   attention_mask=attention_mask, **kwargs)
        # Avoid allocating [batch, sequence, 248320] logits during full SFT.
        hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds,
                            attention_mask=attention_mask, use_cache=False).last_hidden_state
        return CausalLMOutputWithPast(loss=chunked_response_loss(self, hidden, labels))
