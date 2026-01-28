import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration
from typing import Optional

class TextDecoder(nn.Module):
    def __init__(
        self,
        model_name: str = "Salesforce/codet5p-220m",
        d_model: int = 768,
        vocab_size: Optional[int] = None,
    ):
        super().__init__()

        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.decoder_hidden = self.model.config.d_model

        if vocab_size is not None:
            self.model.resize_token_embeddings(vocab_size)

        if d_model != self.decoder_hidden:
            self.encoder_proj = nn.Linear(d_model, self.decoder_hidden)
        else:
            self.encoder_proj = nn.Identity()

    def forward(
        self,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        encoder_hidden_states = self.encoder_proj(encoder_hidden_states)

        outputs = self.model(
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=(encoder_hidden_states,),
            encoder_attention_mask=encoder_attention_mask,
            labels=labels,
            return_dict=True,
        )

        return {
            "logits": outputs.logits,
            "loss": outputs.loss if labels is not None else None,
        }

    @torch.no_grad()
    def generate(
        self,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
        max_length: int = 256,
        num_beams: int = 4,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 0,
    ) -> torch.Tensor:
        encoder_hidden_states = self.encoder_proj(encoder_hidden_states)

        generated = self.model.generate(
            encoder_outputs=(encoder_hidden_states,),
            attention_mask=encoder_attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            do_sample=do_sample,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        return generated
