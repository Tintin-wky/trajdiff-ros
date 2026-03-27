from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import copy

from model.transfuser_config import TransfuserConfig
from model.transfuser_backbone import TransfuserBackbone
from model.transfuser_features import BoundingBox2DIndex
from model.modules.DiT import MLP
from model.modules.planner_head import PlannerHead

from datetime import datetime



class V2TransfuserModel(nn.Module):
    """Torch module for Transfuser."""

    def __init__(self, config: TransfuserConfig):
        """
        Initializes TransFuser torch module.
        :param config: global config dataclass of TransFuser.
        """

        super().__init__()

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]

        self._config = config
        self._backbone = TransfuserBackbone(config)

        self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 feature grid + trajectory
        self._query_embedding = nn.Embedding(1, config.tf_d_model) # only traj

        

        # usually, the BEV features are variable in size.
        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        self._bev_traj_head = nn.Sequential(
            nn.Conv2d(
                config.tf_d_model,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                1,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Sigmoid()
        )
        

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self.with_downsample = config.with_downsample
        self.with_downsample_ratio = config.with_downsample_ratio
        if self.with_downsample:
            if self.with_downsample_ratio == 2:
                self._traj_bev_embedding = nn.Embedding(config.lidar_resolution_height // 8 * config.lidar_resolution_width // 4, config.tf_d_model)
            else:
                self._traj_bev_embedding = nn.Embedding(config.lidar_resolution_height // 16 * config.lidar_resolution_width // 8, config.tf_d_model)
            self._traj_bev_upsample = nn.Sequential(
                nn.Conv2d(
                    config.tf_d_model,
                    config.tf_d_model,
                    kernel_size=(3, 3),
                    stride=1,
                    padding=(1, 1),
                    bias=True,
                ),
                nn.Upsample(
                    size=(config.lidar_resolution_height // 4, config.lidar_resolution_width // 2),
                    mode="bilinear",
                    align_corners=False,
                ),
            )
        else:
            self._traj_bev_embedding = nn.Embedding(config.lidar_resolution_height // 4 * config.lidar_resolution_width // 2, config.tf_d_model)

        self._traj_bev_encoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self._traj_bev_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self.planner_version = config.planner_version


        self._trajectory_head = PlannerHead(
            mode=config.mode,
            channel=config.channel,
            with_mlp_bev_heatmap=config.with_mlp_bev_heatmap,
            dit_layer=config.dit_layer,
            diffusion_max_ts=config.diffusion_max_ts,
            with_pe=config.with_pe,
            noise_schedule=config.noise_schedule,
            bev_num=config.bev_num
            )

        self.heatmap_embedder = MLP(
                channels=[config.tf_d_model + 1, config.tf_d_model],
                enc=True,
            )
        
        self.with_mlp_bev_heatmap = config.with_mlp_bev_heatmap

        self.with_traj_bev_decoder = config.with_traj_bev_decoder

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""
        start_time = datetime.now()
        camera_feature: torch.Tensor = features["camera_feature"]
        lidar_feature: torch.Tensor = features["lidar_feature"]
        status_feature: torch.Tensor = features["status_feature"]
        batch_size = status_feature.shape[0]

        bev_feature_upscale, bev_feature, image_feature = self._backbone(camera_feature, lidar_feature)

        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1) # low res bev
        bev_feature = bev_feature.permute(0, 2, 1)

        status_encoding = self._status_encoding(status_feature) # status encoding

        keyval = torch.concatenate([bev_feature, status_encoding[:, None]], dim=1)
        keyval += self._keyval_embedding.weight[None, ...]

        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
            
        query_out = self._tf_decoder(query, keyval)

        trajectory_query = query_out # no agent

        # get traj bev map
        traj_bev_query = self._traj_bev_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        bev_traj_map = self._traj_bev_encoder(traj_bev_query, keyval)
        bev_traj_map = bev_traj_map.permute(0, 2, 1).contiguous()
        if self.with_downsample:
            if self.with_downsample_ratio == 2:
                bev_traj = bev_traj_map.reshape(batch_size, -1, 64 // 2, 128 // 2) # BS 256 64 128
            else:
                bev_traj = bev_traj_map.reshape(batch_size, -1, 64 // 4, 128 // 4)
            bev_traj = self._traj_bev_upsample(bev_traj)
        else:
            bev_traj = bev_traj_map.reshape(batch_size, -1, 64, 128) # BS 256 64 128
        bev_traj_map = self._bev_traj_head(bev_traj)

        
        output = dict()
        output["bev_traj_map"] = bev_traj_map # BS 1 64 128

        # diffusion
        bev_heatmap = torch.cat((bev_traj_map, bev_traj), dim = 1)
        bev_heatmap = bev_heatmap.flatten(-2, -1).permute(0, 2, 1).contiguous()
        bev_heatmap = self.heatmap_embedder(bev_heatmap)
        output["bev_heatmap"] = bev_heatmap.permute(0, 2, 1).reshape(batch_size, 256, 64, 128)
        # traj_query interact bev_heatmap
        if self.with_traj_bev_decoder:
            trajectory_query = self._traj_bev_decoder(trajectory_query, bev_heatmap)

        if self.with_mlp_bev_heatmap:
            bev_condition = bev_traj_map # bs 1 64 128
        else:
            bev_condition = bev_heatmap # bs 64*128 256

        if self.training:
            if self.planner_version == "sample":
                T = 8
                curr_v = torch.norm(status_feature[:, 4:6], dim=1, keepdim=True)
                targets["trajectory_enc"]=torch.zeros(batch_size, T + 1, 4, device=trajectory_query.device)
                targets["trajectory_enc"][:, 0, 3:4] = curr_v # velocity

            predicted_traj, loss = self._trajectory_head(targets=targets, ego_query=trajectory_query, bev_condition = bev_condition, img_feature=image_feature)

            output["predicted_traj"] = predicted_traj
            if isinstance(loss, dict):
                output["diffusion_loss"] = loss["diffusion_loss"]
                output["trajectory_loss"] = loss["trajectory_loss"]
            else:
                output["diffusion_loss"] = loss
            
        else:
            T = 8
            targets = dict(
                trajectory_enc=torch.zeros(batch_size, T + 1, 4, device=trajectory_query.device),
                action=torch.zeros((batch_size, T, 2), dtype=torch.float, device=trajectory_query.device),
            )
            curr_v = torch.norm(status_feature[:, 4:6], dim=1, keepdim=True)
            targets["trajectory_enc"][:, 0, 3:4] = curr_v # velocity
            predicted_traj = self._trajectory_head(targets=targets, ego_query=trajectory_query, bev_condition = bev_condition, img_feature=image_feature)
            output["trajectory"] = predicted_traj


        return output

class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}

