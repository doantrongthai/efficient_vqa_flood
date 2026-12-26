# --------------------------------------------------------
# OpenVQA (https://github.com/MILVLG/openvqa, commit f8f9966f202d)
# Licensed under The MIT License / Apache-2.0 [see THIRD_PARTY_NOTICES.md]
# Written by Pengbing Gao https://github.com/nbgao
# Minimal diff from openvqa/models/mfb/net.py:
#   - Accepts pre-extracted img_feat (N, C, FRCN_FEAT_SIZE) directly instead of OpenVQA Adapter.
#   - Core embedding -> dropout -> LSTM -> CoAtt -> Linear projection is IDENTICAL to upstream.
# --------------------------------------------------------

from dataclasses import dataclass, field
from typing import Dict, Tuple

import torch
import torch.nn as nn

from .mfb import CoAtt


@dataclass
class OpenVQAMFBCfgs:
    """Exact defaults from openvqa/models/mfb/model_cfgs.py."""

    DATASET: str = "floodvqa"
    HIGH_ORDER: bool = False  # False=MFB, True=MFH
    HIDDEN_SIZE: int = 512
    MFB_K: int = 5
    MFB_O: int = 1000
    LSTM_OUT_SIZE: int = 1024
    WORD_EMBED_SIZE: int = 300
    USE_GLOVE: bool = False
    DROPOUT_R: float = 0.1
    I_GLIMPSES: int = 2
    Q_GLIMPSES: int = 2
    FEAT_SIZE: Dict[str, Dict[str, Tuple[int, int]]] = field(
        default_factory=lambda: {"floodvqa": {"FRCN_FEAT_SIZE": (49, 2048)}}
    )


class Net(nn.Module):
    """Official OpenVQA MFB/MFH + CoAtt model."""

    def __init__(self, __C, pretrained_emb, token_size, answer_size):
        super(Net, self).__init__()
        self.__C = __C

        self.embedding = nn.Embedding(
            num_embeddings=token_size,
            embedding_dim=__C.WORD_EMBED_SIZE,
        )

        # Loading the GloVe embedding weights
        if __C.USE_GLOVE and pretrained_emb is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_emb))

        self.lstm = nn.LSTM(
            input_size=__C.WORD_EMBED_SIZE,
            hidden_size=__C.LSTM_OUT_SIZE,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(__C.DROPOUT_R)
        self.dropout_lstm = nn.Dropout(__C.DROPOUT_R)
        self.backbone = CoAtt(__C)

        if __C.HIGH_ORDER:      # MFH
            self.proj = nn.Linear(2 * __C.MFB_O, answer_size)
        else:                   # MFB
            self.proj = nn.Linear(__C.MFB_O, answer_size)

    def forward(self, img_feat, ques_ix):
        # img_feat: (N, C, FRCN_FEAT_SIZE)
        # Pre-process Language Feature
        ques_feat = self.embedding(ques_ix)     # (N, T, WORD_EMBED_SIZE)
        ques_feat = self.dropout(ques_feat)
        ques_feat, _ = self.lstm(ques_feat)     # (N, T, LSTM_OUT_SIZE)
        ques_feat = self.dropout_lstm(ques_feat)

        z = self.backbone(img_feat, ques_feat)  # MFH:(N, 2*O) / MFB:(N, O)
        proj_feat = self.proj(z)                # (N, answer_size)
        return proj_feat
