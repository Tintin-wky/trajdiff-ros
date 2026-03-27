from typing import Dict

import torch
import torch.nn as nn
from diffusers import DDIMScheduler

from .DiT import TrajDiTV2
import torch.nn.functional as F

def _get_activation_fn(activation: str):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError("activation should be relu/gelu, not {}".format(activation))

class ConditionDecoderLayer(nn.TransformerDecoderLayer):
    __constants__ = ['batch_first', 'norm_first']

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__(d_model=d_model, nhead=nhead)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first,
                                                 **factory_kwargs)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, **factory_kwargs)

        self.norm_first = norm_first
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            self.activation = _get_activation_fn(activation)
        else:
            self.activation = activation

    def __setstate__(self, state):
        if 'activation' not in state:
            state['activation'] = F.relu
        super().__setstate__(state)

    def forward(
        self,
        tgt,
        memory,
        tgt_mask= None,
        memory_mask = None,
        tgt_key_padding_mask = None,
        memory_key_padding_mask = None,
        tgt_is_causal = False,
        memory_is_causal = False,
    ):
        r"""Pass the inputs (and mask) through the decoder layer.

        Args:
            tgt: the sequence to the decoder layer (required).
            memory: the sequence from the last layer of the encoder (required).
            tgt_mask: the mask for the tgt sequence (optional).
            memory_mask: the mask for the memory sequence (optional).
            tgt_key_padding_mask: the mask for the tgt keys per batch (optional).
            memory_key_padding_mask: the mask for the memory keys per batch (optional).
            tgt_is_causal: If specified, applies a causal mask as tgt mask.
                Mutually exclusive with providing tgt_mask. Default: ``False``.
            memory_is_causal: If specified, applies a causal mask as tgt mask.
                Mutually exclusive with providing memory_mask. Default: ``False``.
        Shape:
            see the docs in Transformer class.
        """
        # see Fig. 1 of https://arxiv.org/pdf/2002.04745v1.pdf

        x = tgt

        if self.norm_first:
            x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
            x = x + self._ff_block(self.norm3(x))
        else:
            x = self.norm2(x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask, memory_is_causal))
            x = self.norm3(x + self._ff_block(x))

        return x

    # multihead attention block
    def _mha_block(self, x, mem,
                   attn_mask, key_padding_mask, is_causal: bool = False):
        x = self.multihead_attn(x, mem, mem,
                                attn_mask=attn_mask,
                                key_padding_mask=key_padding_mask,
                                is_causal=is_causal,
                                need_weights=False)[0]
        return self.dropout2(x)

    # feed forward block
    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout3(x)

class PlannerHead(nn.Module):
    """Planner head."""

    def __init__(self, 
                 mode="trajectory", 
                 channel=3, 
                 with_mlp_bev_heatmap=True,
                 dit_layer=1,
                 diffusion_max_ts=1000,
                 d_model=256,
                 frame_num=8,
                 with_pe=False,
                 config=None,
                 noise_schedule="linear",
                 bev_num=64):
        """
        Initializes trajectory head.
        """
        super(PlannerHead, self).__init__()

        self.diffusion_max_ts = diffusion_max_ts
        self.diffusion_scheduler = DDIMScheduler(
            num_train_timesteps=self.diffusion_max_ts,
            beta_schedule="scaled_linear",
            prediction_type="epsilon"
        )

        
        self.loss_fn = nn.MSELoss()

        self.mode = mode
        assert self.mode in ["trajectory", "action", "action_ar", "trajectory_cross", "trajectory_ar"]
        if self.mode == "trajectory" or self.mode == "trajectory_cross":
            assert channel == 3
            bev_pos = True
        elif self.mode == "action":
            assert channel == 2
            bev_pos = False

        self.frame_num = frame_num
        self.d_model = d_model

        self.trajdit = TrajDiTV2(
                        in_channels = channel,
                        out_channels = channel,
                        hidden_size = d_model,
                        frame_num = frame_num,
                        depth = dit_layer,
                        num_heads = 8,
                        mlp_ratio = 4,
                        with_mlp_bev_heatmap = with_mlp_bev_heatmap,
                        with_bev_pos = bev_pos,
                        bev_num = bev_num)

    def norm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = 2*(odo_info_fut_x + 1.2)/56.9 -1
        odo_info_fut_y = 2*(odo_info_fut_y + 20)/46 -1
        odo_info_fut_head = 2*(odo_info_fut_head + 2)/3.9 -1
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    
    def norm_odo_action(self, odo_info_fut):
        odo_info_acc = odo_info_fut[..., 0:1]
        odo_info_heading = odo_info_fut[..., 1:2]

        odo_info_acc = 2 * (odo_info_acc + 16.51) / 33.05 - 1 # min = -16.51 max = 16.54
        odo_info_heading = 2 * (odo_info_heading + 1) / 1.9 - 1 # min = -0.96 max = 0.86

        return torch.cat([odo_info_acc, odo_info_heading], dim=-1)
    
    def denorm_odo(self, odo_info_fut):
        odo_info_fut_x = odo_info_fut[..., 0:1]
        odo_info_fut_y = odo_info_fut[..., 1:2]
        odo_info_fut_head = odo_info_fut[..., 2:3]

        odo_info_fut_x = (odo_info_fut_x + 1)/2 * 56.9 - 1.2
        odo_info_fut_y = (odo_info_fut_y + 1)/2 * 46 - 20
        odo_info_fut_head = (odo_info_fut_head + 1)/2 * 3.9 - 2
        return torch.cat([odo_info_fut_x, odo_info_fut_y, odo_info_fut_head], dim=-1)
    
    def denorm_odo_action(self, odo_info_fut):
        odo_info_acc = odo_info_fut[..., 0:1]
        odo_info_heading = odo_info_fut[..., 1:2]

        odo_info_acc = (odo_info_acc + 1)/2 * 33.05 - 16.51
        odo_info_heading = (odo_info_heading + 1)/2 * 1.9 - 1
        return torch.cat([odo_info_acc, odo_info_heading], dim=-1)
    
    def forward(self, ego_query, bev_condition, targets=None, img_feature=None) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""
        if self.training:
            if "trajectory" in self.mode:
                return self.forward_train_traj(ego_query, bev_condition, targets)
        else:
            if "trajectory" in self.mode:
                return self.forward_test(ego_query, bev_condition, targets)
        
    def forward_train_traj(self, ego_query, bev_condition, targets=None) -> Dict[str, torch.Tensor]:
        trajectory = targets["trajectory"].to(torch.float) # B T 2
        bs, frame, _ = trajectory.shape
        device = trajectory.device

        odo_info_fut = self.norm_odo(trajectory)
        timesteps = torch.randint(0, 1000, (bs,), device=device)
        noise = torch.randn(trajectory.shape, device=device)
        noisy_traj_points = self.diffusion_scheduler.add_noise(
            original_samples=odo_info_fut,
            noise=noise,
            timesteps=timesteps,
        ).float()
        noisy_traj_points = torch.clamp(noisy_traj_points, min=-1, max=1)
        denorm_noisey_traj_points = self.denorm_odo(noisy_traj_points)

        # 4. begin the stacked decoder
        
        predicted_noise = self.trajdit(noisy_traj_points, 
                                       timesteps, 
                                       bev_condition, 
                                       ego_query, 
                                       denorm_x = denorm_noisey_traj_points
                                       )
        
        loss = self.loss_fn(predicted_noise, noise)
        
        return predicted_noise, loss


    def forward_test(self, ego_query, bev_condition, targets=None) -> Dict[str, torch.Tensor]:
        device = bev_condition.device
        batch_size = bev_condition.shape[0]
        noise_traj = torch.randn(batch_size, 8, 3).to(device)
        
        num_inference_steps = 20
        self.diffusion_scheduler.set_timesteps(num_inference_steps)

        denoise_traj_points_list = []
        for t in self.diffusion_scheduler.timesteps:
            with torch.no_grad():

                noisy_traj_points = torch.clamp(noise_traj, min=-1, max=1) # 恢复到原始尺度
                denorm_traj_points = self.denorm_odo(noisy_traj_points)

                # 预测噪声
                noise_pred = self.trajdit(noisy_traj_points, t[None].to(device), bev_condition, ego_query, denorm_traj_points)
                
                # 更新样本（关键步骤）
                noise_traj = self.diffusion_scheduler.step(noise_pred, t, noise_traj).prev_sample

                denoise_traj_points = torch.clamp(noise_traj, min=-1, max=1) # 恢复到原始尺度
                denoise_traj_points = self.denorm_odo(denoise_traj_points)

                denoise_traj_points_list.append(denoise_traj_points)
        
        denoise_traj_points = torch.clamp(noise_traj, min=-1, max=1) # 恢复到原始尺度
        denoise_traj_points = self.denorm_odo(denoise_traj_points)
        # denoise_traj_points_list.append(denoise_traj_points)

        return denoise_traj_points
    
    

    