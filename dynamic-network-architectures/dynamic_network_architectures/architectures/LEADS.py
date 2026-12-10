from typing import Union, Type, List, Tuple
import os

import torch
from einops import rearrange
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from dynamic_network_architectures.building_blocks.sam import TwoWayTransformer
from dynamic_network_architectures.building_blocks.text_encoder import TextContextEncoder
from transformers import AutoTokenizer, LlamaForCausalLM


class PlainConvUNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
        context: bool = True,
        n_prompts: int = 1,
        text_encoder_type: str = "llama3.1-8B",
        llama_rep: str = None,
    ):
        """
        PlainConvUNet with text-image interaction in encoder stages >= align_from_stage.

        In this reviewer variant, tokens strictly before <SEG> are used for interaction,
        and <SEG> itself is excluded.
        """
        super().__init__()
        self.llama_rep = llama_rep or os.environ.get("NNUNET_TEXT_MODEL_PATH")
        if not self.llama_rep:
            raise RuntimeError("Provide llama_rep or set NNUNET_TEXT_MODEL_PATH.")
        self.llama_rep = os.path.expanduser(os.path.expandvars(self.llama_rep))
        self.align_from_stage = 2

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)

        assert len(n_conv_per_stage) == n_stages, (
            "n_conv_per_stage must have as many entries as we have "
            f"resolution stages. here: {n_stages}. "
            f"n_conv_per_stage: {n_conv_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {n_stages} "
            f"stages, so it should have {n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )

        self.encoder = PlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            num_classes,
            n_conv_per_stage_decoder,
            deep_supervision,
            nonlin_first=nonlin_first,
        )

        if isinstance(features_per_stage, int):
            self.features_per_stage = [features_per_stage] * n_stages
        else:
            self.features_per_stage = list(features_per_stage)

        llama_model = LlamaForCausalLM.from_pretrained(
            self.llama_rep,
            torch_dtype=torch.float16,
            device_map="auto",
        ).model

        self.context = context
        if self.context:
            self.feature_size_base = self.features_per_stage[0]
            self.txt_embed_dim = getattr(llama_model, "embed_tokens").embedding_dim

            self.tokenizer = AutoTokenizer.from_pretrained(self.llama_rep)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            self.txt2vis = nn.ModuleList(
                [nn.Linear(self.txt_embed_dim, f) for f in self.features_per_stage]
            )

            self.attn_transformer = nn.ModuleList(
                [
                    TwoWayTransformer(
                        depth=2,
                        embedding_dim=f,
                        mlp_dim=self.feature_size_base * (2 ** i),
                        num_heads=8,
                    )
                    for i, f in enumerate(self.features_per_stage)
                ]
            )

            self.text_encoder = TextContextEncoder(embed_dim=self.txt_embed_dim)
            self.context_length = 8
            self.token_embed_dim = self.text_encoder.text_projection.shape[-1]
            self.contexts = nn.Parameter(
                torch.randn(n_prompts, self.context_length, self.token_embed_dim)
            )

            for param in self.text_encoder.parameters():
                param.requires_grad_(False)

            if text_encoder_type.find("llama") >= 0:
                self.text_encoder.llm = True
                self.text_encoder.transformer = llama_model

                self.tokenizer._add_tokens(["<SEG>"], special_tokens=True)
                self.text_encoder.transformer.resize_token_embeddings(len(self.tokenizer) + 1)
                self.text_encoder.token_embedding = self.text_encoder.transformer.embed_tokens

                for name, param in self.text_encoder.transformer.named_parameters():
                    if "embed_tokens" not in name:
                        param.requires_grad_(False)

                seg_id = self.tokenizer.convert_tokens_to_ids("<SEG>")
                embedding_layer = self.text_encoder.token_embedding
                embedding_layer.weight.data = embedding_layer.weight.data.float()

                # Keep training signal only on the <SEG> embedding row.
                def mask_grad(grad):
                    mask = torch.zeros_like(grad, dtype=grad.dtype)
                    mask[seg_id] = 1
                    return grad * mask

                embedding_layer.weight.register_hook(mask_grad)

    def _encode_text_tokens_all(self, text_tokens, device):
        """
        Encode text with context injection and return per-token hidden states.

        Returns:
          hidden: (B, T, C)
          valid_mask: (B, T), where 1 means token participates in interaction.
        """
        tok = text_tokens.to(device)
        x_text = self.text_encoder.token_embedding(tok)
        B, N1, C = x_text.shape

        if getattr(self.tokenizer, "pad_token_id", None) is not None:
            base_mask = (tok != self.tokenizer.pad_token_id).long()
        else:
            base_mask = torch.ones_like(tok, dtype=torch.long)

        seg_id = None
        try:
            seg_id = self.tokenizer.convert_tokens_to_ids("<SEG>")
        except Exception:
            seg_id = None

        if isinstance(seg_id, int) and seg_id >= 0:
            seg_hits = tok == seg_id
            has_seg = seg_hits.any(dim=1)
            first_seg = torch.where(
                has_seg,
                seg_hits.float().argmax(dim=1),
                torch.zeros(B, dtype=torch.long, device=tok.device),
            )
            pos = torch.arange(N1, device=tok.device).unsqueeze(0)
            # Strictly exclude <SEG> itself from interaction.
            seg_mask = pos < first_seg.unsqueeze(1)
            base_mask = torch.where(has_seg.unsqueeze(1), seg_mask, base_mask.bool()).long()

        if self.context and self.contexts is not None:
            P, N2, C_ctx = self.contexts.shape
            assert C_ctx == C, f"context dim {C_ctx} != token dim {C}"

            ctx = self.contexts.to(device=device, dtype=x_text.dtype)
            x_rep = x_text.reshape(1, B, N1, C).expand(P, B, N1, C)
            ctx_rep = ctx.reshape(P, 1, N2, C).expand(P, B, N2, C)

            # Context insertion follows TextContextEncoder convention:
            # [BOS] + learnable context + remaining text tokens.
            x_all = torch.cat([x_rep[:, :, 0:1], ctx_rep, x_rep[:, :, 1:]], dim=2)
            x_all = rearrange(x_all, "p b n c -> (p b) n c")

            mask_rep = base_mask.reshape(1, B, N1).expand(P, B, N1)
            ctx_mask = torch.ones((P, B, N2), device=tok.device, dtype=base_mask.dtype)
            mask_all = torch.cat([mask_rep[:, :, 0:1], ctx_mask, mask_rep[:, :, 1:]], dim=2)
            attn_mask = rearrange(mask_all, "p b n -> (p b) n")
            p_eff = P
        else:
            x_all = x_text
            mask_all = base_mask
            attn_mask = base_mask
            p_eff = 1

        try:
            out = self.text_encoder.transformer(
                inputs_embeds=x_all,
                attention_mask=attn_mask,
                use_cache=False,
                return_dict=True,
            )
            hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        except TypeError:
            out = self.text_encoder.transformer(inputs_embeds=x_all, attention_mask=attn_mask)
            hidden = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state

        hidden = rearrange(hidden, "(p b) n c -> b (p n) c", b=B, p=p_eff)
        if self.context and self.contexts is not None:
            valid_mask = rearrange(mask_all, "p b n -> b (p n)")
        else:
            valid_mask = base_mask

        return hidden, valid_mask

    def _interactive_alignment_single(self, skip_feature, layer_idx, text_features, text_mask):
        """Align one encoder feature map with valid text tokens for each sample."""
        assert skip_feature.shape[0] == text_features.shape[0], (
            f"Batch size mismatch: feature {skip_feature.shape[0]}, text {text_features.shape[0]}"
        )

        updated_list = []
        for b in range(skip_feature.shape[0]):
            valid_idx = torch.where(text_mask[b] > 0)[0]
            if valid_idx.numel() == 0:
                valid_idx = torch.tensor([0], device=skip_feature.device, dtype=torch.long)

            txt_b = text_features[b : b + 1, valid_idx, :]
            proj_b = self.txt2vis[layer_idx](txt_b)
            _, updated_b = self.attn_transformer[layer_idx](
                skip_feature[b : b + 1], None, proj_b
            )
            updated_list.append(updated_b)

        return torch.cat(updated_list, dim=0)

    def forward(self, x, text_tokens):
        if self.context:
            text_features, text_mask = self._encode_text_tokens_all(text_tokens, x.device)
        else:
            text_features, text_mask = None, None

        ret = []
        for i, stage in enumerate(self.encoder.stages):
            x = stage(x)
            if self.context and i >= self.align_from_stage:
                x = self._interactive_alignment_single(x, i, text_features, text_mask)
            ret.append(x)

        skips = ret if self.encoder.return_skips else ret[-1]
        out = self.decoder(skips)
        return out

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), (
            "just give the image size without color/feature channels or "
            "batch channel. Do not give input_size=(b, c, x, y(, z)). "
            "Give input_size=(x, y(, z))!"
        )
        return self.encoder.compute_conv_feature_map_size(
            input_size
        ) + self.decoder.compute_conv_feature_map_size(input_size)

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
