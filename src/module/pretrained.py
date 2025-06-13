from dataclasses import dataclass

import torch
import torch.nn as nn
import pytorch_lightning as pl
from transformers import PreTrainedModel
from transformers.models.wavlm.modeling_wavlm import WavLMModel
from transformers.models.hubert.modeling_hubert import HubertModel
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model


@dataclass
class PretrainedRegularisationConfig:
    pretrained_reg_gradient_checkpointing: bool = False
    pretrained_reg_activation_dropout: float = 0.0
    pretrained_reg_attention_dropout: float = 0.1
    pretrained_reg_feat_proj_dropout: float = 0.1
    pretrained_reg_hidden_dropout: float = 0.1
    pretrained_reg_layerdrop: float = 0.05
    pretrained_reg_mask_feature_length: int = 10
    pretrained_reg_mask_feature_prob: float = 0.0
    pretrained_reg_mask_time_length: int = 10
    pretrained_reg_mask_time_prob: float = 0.05

@dataclass
class PretrainedModuleConfig(PretrainedRegularisationConfig):
    pretrained_huggingface_id: str = 'microsoft/wavlm-large'
    pretrained_reset_weights: bool = True
    
    pretrained_return_inter_layer: bool = True
    pretrained_inter_layer_start: int = 0
    pretrained_inter_layer_stop: int = 12
    pretrained_insert_cls_token: bool = False
    pretrained_parameterize_cls_token: bool = False
    pretrained_cls_token_const_val: float = 1

    use_pretrained_reg_config: bool = True

class PretrainedModule(pl.LightningModule):
    def __init__(
        self,
        cfg: PretrainedModuleConfig
    ):
        super().__init__()
        self.cfg = cfg

        self.model = self.load_pretrained_model(cfg)

        if "large" in cfg.pretrained_huggingface_id:
            self._feature_dim = 1024
        elif "base" in cfg.pretrained_huggingface_id:
            self._feature_dim = 768
        else:
            raise ValueError("cannot determine num features")

        self.return_inter_layer = cfg.pretrained_return_inter_layer
        self.inter_layer_start = cfg.pretrained_inter_layer_start
        self.inter_layer_stop = cfg.pretrained_inter_layer_stop

        self.insert_cls_token = cfg.pretrained_insert_cls_token
        self.cls_token_constant = cfg.pretrained_cls_token_const_val
        self.parameterize_cls_token = cfg.pretrained_parameterize_cls_token
        if cfg.pretrained_parameterize_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(self._feature_dim))

    @property
    def feature_dim(self):
        return self._feature_dim
        
    def forward(self, wav_input: torch.Tensor):
        # wav_input has shape [BATCH_SIZE, NUM_SAMPLES]
        if self.insert_cls_token:
            features = self.model.feature_extractor(wav_input)
            features = features.transpose(1, 2)
            features = self.model.feature_projection(features)
            if not self.parameterize_cls_token:
                cls_token = (
                    torch.ones((wav_input.shape[0], 1, self._feature_dim), device=wav_input.device)
                    * self.cls_token_constant
                )
            else:
                cls_token = self.cls_token.expand(wav_input.shape[0], 1, self._feature_dim)
            if isinstance(features, tuple):
                sequence = torch.cat([cls_token, features[0]], dim=1)
            else:
                sequence = torch.cat([cls_token, features], dim=1)

            encoder_output = self.model.encoder(sequence,output_hidden_states=True)
            if self.return_inter_layer:
                feat_list = []
                for i in range(self.model.config.num_hidden_layers+1):
                    feat_list.append(encoder_output.hidden_states[i].transpose(1, 2))
                    embedding = feat_list[self.inter_layer_start+1:self.inter_layer_stop+1]
            else:
                embedding = encoder_output.last_hidden_state
                embedding = embedding.transpose(1, 2)

        else:
            output = self.model(wav_input, output_hidden_states=True)
            if self.return_inter_layer:
                feat_list = []
                for i in range(self.model.config.num_hidden_layers+1):
                    feat_list.append(output.hidden_states[i].transpose(1, 2))
                embedding = feat_list[self.inter_layer_start+1:self.inter_layer_stop+1]
            else:
                embedding = output.last_hidden_state
                embedding = embedding.transpose(1, 2)

        # return an embedding with shape [BATCH_SIZE, NUM_FEATURES, NUM_FRAMES]
        return embedding

    @staticmethod
    def load_pretrained_model(cfg: PretrainedModuleConfig) -> PreTrainedModel:
        if 'wav2vec2' in cfg.pretrained_huggingface_id:
            pretrained_model_class = Wav2Vec2Model
        elif 'hubert' in cfg.pretrained_huggingface_id:
            pretrained_model_class = HubertModel
        elif 'wavlm' in cfg.pretrained_huggingface_id:
            pretrained_model_class = WavLMModel
        else:
            raise ValueError(f'{cfg.pretrained_huggingface_id} not supported')
        
        if cfg.use_pretrained_reg_config:
            pretrained_model = pretrained_model_class.from_pretrained(
                cfg.pretrained_huggingface_id,
                # overwrite values in config
                # gradient_checkpointing=cfg.pretrained_reg_gradient_checkpointing,
                activation_dropout=cfg.pretrained_reg_activation_dropout,
                attention_dropout=cfg.pretrained_reg_attention_dropout,
                feat_proj_dropout=cfg.pretrained_reg_feat_proj_dropout,
                hidden_dropout=cfg.pretrained_reg_hidden_dropout,
                layerdrop=cfg.pretrained_reg_layerdrop,
                mask_feature_length=cfg.pretrained_reg_mask_feature_length,
                mask_feature_prob=cfg.pretrained_reg_mask_feature_prob,
                mask_time_length=cfg.pretrained_reg_mask_time_length,
                mask_time_prob=cfg.pretrained_reg_mask_time_prob,
            )
        else:
            print(f'load pretrained model: {cfg.pretrained_huggingface_id}')
            pretrained_model = pretrained_model_class.from_pretrained(cfg.pretrained_huggingface_id)
        return pretrained_model
    