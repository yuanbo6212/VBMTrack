"""Validity-aware Brick Memory CSTrack variant.

This model keeps the original shared tokenizer/backbone/head design of CSTrack,
but replaces the static RGB-X compacting block with validity-aware compact fusion
and replaces the FIFO temporal token list with a typed brick memory.
"""
import os
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from lib.models.aqatrack.hivit import hivit_base
from lib.models.aqatrack.fast_itpn import fast_itpn_base_3324_patch16_224
from lib.models.layers.head import build_box_head
from lib.models.layers.frozen_bn import FrozenBatchNorm2d
from lib.utils.box_ops import box_xyxy_to_cxcywh
from torch.nn.modules.transformer import _get_clones


def conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1, freeze_bn=False):
    if freeze_bn:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=True),
            FrozenBatchNorm2d(out_planes),
            nn.ReLU(inplace=True))
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                  padding=padding, dilation=dilation, bias=True),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True))


class ConfidencePred(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1_ctr = conv(5, 16)
        self.conv2_ctr = conv(16, 8)
        self.conv3_ctr = conv(8, 4)
        self.conv4_ctr = conv(4, 2)
        self.conv5_ctr = nn.Conv2d(2, 1, kernel_size=1)
        self.fc1 = nn.Linear(256, 512)
        self.fc2 = nn.Linear(512, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        x = self.conv1_ctr(x)
        x = self.conv2_ctr(x)
        x = self.conv3_ctr(x)
        x = self.conv4_ctr(x)
        x = self.conv5_ctr(x)
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        return self.sigmoid(self.fc2(x))


class TaskClsBranch(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, output_dim=4):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)


class ModalityReliabilityEstimator(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.token_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )
        self.global_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.norm(x)
        token_logits = self.token_head(x)
        token_alpha = torch.sigmoid(token_logits)
        pooled = x.mean(dim=1)
        global_alpha = torch.sigmoid(self.global_head(pooled))
        return token_alpha, global_alpha


class TokenCrossAlign(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.out_norm = nn.LayerNorm(dim)
    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn)
        return self.out_norm(q + self.proj(attn_out))


class SimpleCrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn)
        x = self.out_norm(q + attn_out)
        x = x + self.ffn(x)
        return x


class RetrievalGuidance(nn.Module):
    def __init__(self, dim: int, heads: int = 8, neg_suppress: float = 0.35):
        super().__init__()
        self.pos_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.neg_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.neg_suppress = neg_suppress
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, search_tokens: torch.Tensor, pos_ctx: Optional[torch.Tensor], neg_ctx: Optional[torch.Tensor]) -> torch.Tensor:
        out = search_tokens
        if pos_ctx is not None and pos_ctx.numel() > 0:
            pos_update, _ = self.pos_attn(search_tokens, pos_ctx, pos_ctx)
            out = out + pos_update
        if neg_ctx is not None and neg_ctx.numel() > 0:
            neg_update, _ = self.neg_attn(search_tokens, neg_ctx, neg_ctx)
            out = out - self.neg_suppress * neg_update
        out = self.norm(out)
        out = out + self.ffn(out)
        return out


class MotionValueEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.motion = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim))
        self.valid = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))

    def encode_motion(self, delta_box: torch.Tensor) -> torch.Tensor:
        return self.motion(delta_box)

    def encode_valid(self, stats: torch.Tensor) -> torch.Tensor:
        return self.valid(stats)


class ValidityAwareSCM(nn.Module):
    def __init__(self, dim: int, query_tokens: int = 4, heads: int = 8, use_reliability: bool = True,
                 use_alignment: bool = True):
        super().__init__()
        self.use_reliability = use_reliability
        self.use_alignment = use_alignment
        self.rel_rgb = ModalityReliabilityEstimator(dim)
        self.rel_x = ModalityReliabilityEstimator(dim)
        self.align_x_to_rgb = TokenCrossAlign(dim, heads=heads)
        self.align_rgb_to_x = TokenCrossAlign(dim, heads=heads)
        self.cross_rgb = SimpleCrossAttentionBlock(dim, heads=heads)
        self.cross_x = SimpleCrossAttentionBlock(dim, heads=heads)
        self.q_rgb = nn.Parameter(torch.randn(1, query_tokens, dim) * 0.02)
        self.q_x = nn.Parameter(torch.randn(1, query_tokens, dim) * 0.02)
        self.query_tokens = query_tokens

    def forward(self, x_rgb: torch.Tensor, x_x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        token_alpha_rgb, global_rgb = self.rel_rgb(x_rgb)
        token_alpha_x, global_x = self.rel_x(x_x)

        if self.use_alignment:
            x_x_aligned = self.align_x_to_rgb(x_x, x_rgb)
            x_rgb_aligned = self.align_rgb_to_x(x_rgb, x_x)
        else:
            x_x_aligned = x_x
            x_rgb_aligned = x_rgb

        if self.use_reliability:
            gamma = torch.softmax(torch.cat([global_rgb, global_x], dim=1), dim=1)
            gamma_rgb = gamma[:, :1].unsqueeze(-1)
            gamma_x = gamma[:, 1:].unsqueeze(-1)
            x_rgb_weighted = token_alpha_rgb * x_rgb_aligned
            x_x_weighted = token_alpha_x * x_x_aligned
        else:
            gamma_rgb = torch.full((x_rgb.shape[0], 1, 1), 0.5, device=x_rgb.device)
            gamma_x = torch.full((x_rgb.shape[0], 1, 1), 0.5, device=x_rgb.device)
            token_alpha_rgb = torch.ones(x_rgb.shape[0], x_rgb.shape[1], 1, device=x_rgb.device)
            token_alpha_x = torch.ones_like(token_alpha_rgb)
            x_rgb_weighted = x_rgb_aligned
            x_x_weighted = x_x_aligned

        q_rgb = self.q_rgb.expand(x_rgb.shape[0], -1, -1)
        q_x = self.q_x.expand(x_rgb.shape[0], -1, -1)
        rgb_stream = torch.cat([q_rgb, x_rgb_weighted], dim=1)
        x_stream = torch.cat([q_x, x_x_weighted], dim=1)

        rgb_stream = self.cross_rgb(rgb_stream, x_stream)
        x_stream = self.cross_x(x_stream, rgb_stream)

        q_rgb_out = rgb_stream[:, :self.query_tokens] * gamma_rgb
        q_x_out = x_stream[:, :self.query_tokens] * gamma_x
        rgb_tokens = rgb_stream[:, self.query_tokens:]
        x_tokens = x_stream[:, self.query_tokens:]
        compact_tokens = gamma_rgb * rgb_tokens + gamma_x * x_tokens
        out = torch.cat([q_rgb_out, q_x_out, compact_tokens], dim=1)

        align_w = 0.5 * (token_alpha_rgb.squeeze(-1) + token_alpha_x.squeeze(-1))
        align_w = align_w / (align_w.sum(dim=1, keepdim=True) + 1e-6)
        token_align = F.cosine_similarity(rgb_tokens, x_tokens, dim=-1)
        target_align = (token_align * align_w).sum(dim=1)
        aux = {
            'gamma': torch.cat([gamma_rgb.squeeze(-1), gamma_x.squeeze(-1)], dim=1),
            'alpha_rgb': token_alpha_rgb,
            'alpha_x': token_alpha_x,
            'align_score': target_align,
        }
        return out, aux


class TypedBrickMemory:
    def __init__(self, short_len: int, long_len: int, conf_thr: float, novelty_thr: float, valid_thr: float,
                 use_longterm: bool = True, use_distractor: bool = True):
        self.short_len = short_len
        self.long_len = long_len
        self.conf_thr = conf_thr
        self.novelty_thr = novelty_thr
        self.valid_thr = valid_thr
        self.use_longterm = use_longterm
        self.use_distractor = use_distractor
        self.reset()

    def reset(self):
        self.short = []
        self.long = []

    @staticmethod
    def _avg(tokens: torch.Tensor) -> torch.Tensor:
        return tokens.mean(dim=0, keepdim=True)

    def update(self, app: torch.Tensor, motion: torch.Tensor, valid: torch.Tensor, distractor: torch.Tensor,
               confidence: float, valid_score: float = 0.5, delta_box: Optional[torch.Tensor] = None):
        brick = {
            'app': app.detach(),
            'motion': motion.detach(),
            'valid': valid.detach(),
            'distractor': distractor.detach() if distractor is not None else None,
            'delta_box': delta_box.detach() if delta_box is not None else None,
            'confidence': float(confidence),
        }
        self.short.append(brick)
        if len(self.short) > self.short_len:
            self.short.pop(0)

        if not self.use_longterm:
            return
        valid_score = float(valid_score)
        app_proto = self._avg(app)
        novelty = 1.0
        if len(self.long) > 0:
            sims = []
            for item in self.long:
                proto = self._avg(item['app'])
                sims.append(F.cosine_similarity(app_proto, proto).mean().item())
            novelty = 1.0 - max(sims)
        if confidence >= self.conf_thr and valid_score >= self.valid_thr and novelty >= self.novelty_thr:
            self.long.append(brick)
            if len(self.long) > self.long_len:
                self.long.pop(0)

    def get_recent_delta(self, device: torch.device) -> Optional[torch.Tensor]:
        if len(self.short) == 0:
            return None
        delta_box = self.short[-1].get('delta_box')
        if delta_box is None:
            return None
        return delta_box.to(device)

    def get_recent_confidence(self) -> float:
        if len(self.short) == 0:
            return 0.5
        return float(self.short[-1].get('confidence', 0.5))

    def _score_item(self, query_app: torch.Tensor, query_motion: torch.Tensor, query_valid: torch.Tensor, item: Dict[str, torch.Tensor]) -> float:
        s_app = F.cosine_similarity(query_app, self._avg(item['app'])).mean().item()
        s_mot = F.cosine_similarity(query_motion, item['motion']).mean().item()
        s_val = F.cosine_similarity(query_valid, item['valid']).mean().item()
        s_dis = 0.0
        if self.use_distractor and item.get('distractor') is not None and item['distractor'].numel() > 0:
            s_dis = F.cosine_similarity(query_app, self._avg(item['distractor'])).mean().item()
        return s_app + 0.25 * s_mot + 0.25 * s_val - 0.3 * s_dis

    def retrieve(self, query_app: torch.Tensor, query_motion: torch.Tensor, query_valid: torch.Tensor,
                 r_short: int, r_long: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        pos_tokens = []
        neg_tokens = []
        if len(self.short) > 0:
            scored = sorted(self.short, key=lambda x: self._score_item(query_app, query_motion, query_valid, x), reverse=True)
            for item in scored[:r_short]:
                pos_tokens.extend([item['app'], item['motion'], item['valid']])
                if self.use_distractor and item.get('distractor') is not None:
                    neg_tokens.append(item['distractor'])
        if len(self.long) > 0:
            scored = sorted(self.long, key=lambda x: self._score_item(query_app, query_motion, query_valid, x), reverse=True)
            for item in scored[:r_long]:
                pos_tokens.extend([item['app'], item['motion'], item['valid']])
                if self.use_distractor and item.get('distractor') is not None:
                    neg_tokens.append(item['distractor'])
        pos_ctx = torch.cat(pos_tokens, dim=0).unsqueeze(0) if len(pos_tokens) > 0 else None
        neg_ctx = torch.cat(neg_tokens, dim=0).unsqueeze(0) if len(neg_tokens) > 0 else None
        return pos_ctx, neg_ctx


class CSTRACK_VBM(nn.Module):
    def __init__(self, transformer, box_head, cfg, aux_loss=False, head_type="CENTER"):
        super().__init__()
        self.backbone = transformer
        self.box_head = box_head
        self.aux_loss = aux_loss
        self.head_type = head_type
        self.cfg = cfg
        self.query_len = 1
        self.compact_queries = int(cfg.MODEL.VBM.QUERY_TOKENS)
        self.total_query_tokens = self.compact_queries * 2
        self.cls_prompts_pos = nn.Embedding(num_embeddings=self.query_len + self.total_query_tokens, embedding_dim=cfg.MODEL.HIDDEN_DIM)
        self.task_cls = TaskClsBranch(input_dim=cfg.MODEL.HIDDEN_DIM)
        self.confidence_pred = ConfidencePred()
        self.feat_sz_s = int(box_head.feat_sz)
        self.feat_len_s = int(box_head.feat_sz ** 2)
        self.template_len = self.backbone.pos_embed_z.shape[1]
        self.search_len = self.backbone.pos_embed_x.shape[1]
        self.scm = ValidityAwareSCM(
            dim=cfg.MODEL.HIDDEN_DIM,
            query_tokens=self.compact_queries,
            heads=cfg.MODEL.VBM.ATTN_HEADS,
            use_reliability=cfg.MODEL.VBM.ENABLE_RELIABILITY,
            use_alignment=cfg.MODEL.VBM.ENABLE_ALIGNMENT,
        )
        self.retrieval_guidance = RetrievalGuidance(cfg.MODEL.HIDDEN_DIM, heads=cfg.MODEL.VBM.ATTN_HEADS,
                                                    neg_suppress=cfg.MODEL.VBM.NEG_SUPPRESS)
        self.motion_value = MotionValueEncoder(cfg.MODEL.HIDDEN_DIM)
        self.register_buffer('grid_x', torch.arange(self.feat_sz_s, dtype=torch.float32), persistent=False)
        self.register_buffer('grid_y', torch.arange(self.feat_sz_s, dtype=torch.float32), persistent=False)

    @staticmethod
    def _ensure_six_channel(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 3:
            return torch.cat([x, x], dim=1)
        return x

    def build_position(self, batch_size: int, device: torch.device) -> torch.Tensor:
        cls_prompts_pos = self.cls_prompts_pos.weight.unsqueeze(0).to(device)
        pos = torch.cat([cls_prompts_pos, self.backbone.pos_embed_z.to(device), self.backbone.pos_embed_x.to(device)], dim=1)
        return pos.repeat(batch_size, 1, 1)

    def forward_backbone(self, template_list: List[torch.Tensor], search_tensor: torch.Tensor,
                         bbox_masks: List[torch.Tensor], update_cls_token=None):
        template_list = [self._ensure_six_channel(item) for item in template_list]
        search_tensor = self._ensure_six_channel(search_tensor)
        template_rgb = [template_list[0][:, :3], template_list[1][:, :3]]
        template_x = [template_list[0][:, 3:], template_list[1][:, 3:]]
        search_rgb = search_tensor[:, :3]
        search_x = search_tensor[:, 3:]
        x_rgb, _ = self.backbone.forward_features_pe(z=template_rgb, x=search_rgb, soft_token_template_mask=bbox_masks)
        x_x, _ = self.backbone.forward_features_pe(z=template_x, x=search_x, soft_token_template_mask=bbox_masks)
        x_compact, compact_aux = self.scm(x_rgb, x_x)
        x_pos = self.build_position(x_compact.shape[0], x_compact.device)
        x, aux_dict = self.backbone.forward_features_stage3(x_compact, update_cls_token, x_pos)
        aux_dict.update(compact_aux)
        return x, aux_dict

    def _split_tokens(self, x_item: torch.Tensor):
        # x_item includes cls + query tokens + compacted raw tokens (template + search)
        query_offset = 1 + self.total_query_tokens
        template_tokens = x_item[:, query_offset: query_offset + self.template_len]
        search_tokens = x_item[:, -self.search_len:]
        return template_tokens, search_tokens

    def _seed_heatmap(self, search_tokens: torch.Tensor, template_tokens: torch.Tensor, h_v: torch.Tensor) -> torch.Tensor:
        sim = torch.matmul(search_tokens, template_tokens.transpose(1, 2)).mean(-1)
        sim = self._normalize_1d(sim)
        return 0.75 * sim + 0.25 * self._normalize_1d(h_v)

    @staticmethod
    def _normalize_1d(t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        t_min = t.min(dim=1, keepdim=True).values
        t_max = t.max(dim=1, keepdim=True).values
        return (t - t_min) / (t_max - t_min + eps)

    def _gaussian_heatmap(self, pred_bbox: torch.Tensor, map_size: Optional[int] = None):
        if map_size is None:
            map_size = self.feat_sz_s
        pred_bbox = pred_bbox * map_size
        res = []
        device = pred_bbox.device
        yy, xx = torch.meshgrid(torch.arange(map_size, device=device, dtype=torch.float32),
                                torch.arange(map_size, device=device, dtype=torch.float32), indexing='ij')
        for b in range(pred_bbox.shape[0]):
            cx = pred_bbox[b, 0, 0]
            cy = pred_bbox[b, 0, 1]
            w = pred_bbox[b, 0, 2].clamp(min=1.0)
            h = pred_bbox[b, 0, 3].clamp(min=1.0)
            g = torch.exp(-0.5 * (((xx - cx) / (w / 3.0 + 1e-6)) ** 2 + ((yy - cy) / (h / 3.0 + 1e-6)) ** 2))
            res.append(g.reshape(1, -1))
        return torch.cat(res, dim=0)

    def _build_bricks(self, search_tokens: torch.Tensor, template_tokens: torch.Tensor, pred_bbox: torch.Tensor,
                      gamma: torch.Tensor, alpha_rgb: torch.Tensor, alpha_x: torch.Tensor,
                      prev_bbox_xywh: Optional[torch.Tensor], current_bbox_xywh: torch.Tensor,
                      best_score: torch.Tensor):
        # search reliability maps
        alpha_rgb_s = alpha_rgb[:, -self.search_len:, 0]
        alpha_x_s = alpha_x[:, -self.search_len:, 0]
        h_v = 0.5 * (alpha_rgb_s + alpha_x_s)
        h_i = torch.matmul(torch.matmul(search_tokens, search_tokens.transpose(1, 2)), search_tokens)
        h_i = torch.matmul(h_i, template_tokens.transpose(1, 2)).mean(-1)
        h_i = self._normalize_1d(h_i)
        h_f = self._normalize_1d(self._gaussian_heatmap(pred_bbox))
        h_tar = self.cfg.MODEL.VBM.HEATMAP_W_I * h_i + self.cfg.MODEL.VBM.HEATMAP_W_F * h_f + self.cfg.MODEL.VBM.HEATMAP_W_V * self._normalize_1d(h_v)

        app_k = max(1, min(self.cfg.MODEL.VBM.APP_BRICKS, search_tokens.shape[1]))
        dis_k = min(self.cfg.MODEL.VBM.DIST_BRICKS, search_tokens.shape[1])
        app_idx = torch.topk(h_tar, k=app_k, dim=1).indices
        app_idx = torch.sort(app_idx, dim=1).values
        app_bricks = torch.gather(search_tokens, 1, app_idx.unsqueeze(-1).expand(-1, -1, search_tokens.shape[-1]))

        # simple distractor mask: outside coarse predicted box support via gaussian low-prob region, but high h_i
        if dis_k > 0:
            distractor_scores = h_i - 0.5 * h_f
            dis_idx = torch.topk(distractor_scores, k=dis_k, dim=1).indices
            dis_idx = torch.sort(dis_idx, dim=1).values
            dis_bricks = torch.gather(search_tokens, 1, dis_idx.unsqueeze(-1).expand(-1, -1, search_tokens.shape[-1]))
        else:
            dis_bricks = search_tokens[:, :0]

        if prev_bbox_xywh is None:
            delta = torch.zeros_like(current_bbox_xywh)
        else:
            delta = current_bbox_xywh - prev_bbox_xywh
        motion_token = self.motion_value.encode_motion(delta)
        uncertainty = 1.0 - best_score.detach().clamp(0, 1)
        valid_stats = torch.cat([gamma, uncertainty.unsqueeze(-1)], dim=1)
        valid_token = self.motion_value.encode_valid(valid_stats)

        # Encourage retrieved target bricks to stay close to the template prototype
        # while separating them from high-response distractor bricks.
        template_proto = F.normalize(template_tokens.mean(dim=1), dim=-1)
        pos_proto = F.normalize(app_bricks.mean(dim=1), dim=-1)
        pos_align = F.cosine_similarity(pos_proto, template_proto, dim=-1)
        if dis_bricks.shape[1] > 0:
            neg_proto = F.normalize(dis_bricks.mean(dim=1), dim=-1)
            neg_align = F.cosine_similarity(neg_proto, template_proto, dim=-1)
            pos_neg = F.cosine_similarity(pos_proto, neg_proto, dim=-1)
            mem_aux = (
                F.relu(self.cfg.MODEL.VBM.MEMORY_MARGIN - pos_align + neg_align).mean()
                + self.cfg.MODEL.VBM.MEMORY_SEP_WEIGHT * F.relu(pos_neg - 0.1).mean()
            )
        else:
            mem_aux = (1.0 - pos_align).mean()

        return {
            'h_i': h_i,
            'h_f': h_f,
            'h_v': h_v,
            'h_tar': h_tar,
            'app': app_bricks,
            'distractor': dis_bricks,
            'motion': motion_token,
            'valid': valid_token,
            'delta_box': delta.detach(),
            'mem_aux': mem_aux,
        }

    def forward_head(self, search_tokens: torch.Tensor, gt_score_map=None):
        opt = (search_tokens.unsqueeze(-1)).permute((0, 3, 2, 1)).contiguous()
        bs, Nq, C, HW = opt.size()
        opt_feat = opt.view(-1, C, self.feat_sz_s, self.feat_sz_s)
        if self.head_type == 'CORNER':
            pred_box, score_map = self.box_head(opt_feat, True)
            outputs_coord = box_xyxy_to_cxcywh(pred_box)
            return {'pred_boxes': outputs_coord.view(bs, Nq, 4), 'score_map': score_map}
        score_map_ctr, bbox, size_map, offset_map = self.box_head(opt_feat, gt_score_map)
        score_map = torch.cat([score_map_ctr, size_map, offset_map], dim=1)
        confidence_pred = self.confidence_pred(score_map)
        return {
            'pred_boxes': bbox.view(bs, Nq, 4),
            'score_map': score_map_ctr,
            'size_map': size_map,
            'offset_map': offset_map,
            'confidence_pred': confidence_pred,
        }

    def _flatten_outputs(self, output_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        out = {}
        for key in output_list[0].keys():
            if torch.is_tensor(output_list[0][key]):
                out[key] = torch.cat([item[key] for item in output_list], dim=0)
            else:
                out[key] = [item[key] for item in output_list]
        return out

    def _make_memory_bank(self, batch_size: int):
        return [TypedBrickMemory(
            short_len=self.cfg.MODEL.VBM.SHORT_TERM_LEN,
            long_len=self.cfg.MODEL.VBM.LONG_TERM_LEN,
            conf_thr=self.cfg.MODEL.VBM.LONGTERM_CONF_THR,
            novelty_thr=self.cfg.MODEL.VBM.LONGTERM_NOVELTY_THR,
            valid_thr=self.cfg.MODEL.VBM.LONGTERM_VALID_THR,
            use_longterm=self.cfg.MODEL.VBM.ENABLE_LONGTERM,
            use_distractor=self.cfg.MODEL.VBM.ENABLE_DISTRACTOR,
        ) for _ in range(batch_size)]

    def forward(self, template: List[torch.Tensor], search: List[torch.Tensor], soft_token_template_mask=None,
                update_cls_token=None, memory_state=None, prev_bbox=None, first_frame_flag=False, training=True):
        if not isinstance(search, list):
            search = [search]
        batch_size = template[0].shape[0]
        if memory_state is None or first_frame_flag:
            memory_bank = self._make_memory_bank(batch_size)
        else:
            memory_bank = memory_state
        prev_bbox_seq = prev_bbox
        output_list = []
        task_res_list = []
        gamma_list = []
        align_losses = []
        mem_losses = []
        current_prev_bbox = prev_bbox_seq

        for t, search_item in enumerate(search):
            x_item, aux_dict = self.forward_backbone(template, search_item, soft_token_template_mask, update_cls_token)
            cls_token = x_item[:, 0, :]
            task_res_list.append(self.task_cls(cls_token))
            template_tokens, search_tokens = self._split_tokens(x_item)

            gamma = aux_dict['gamma']
            gamma_list.append(gamma)
            align_losses.append((1.0 - aux_dict['align_score']).mean().unsqueeze(0))

            if self.cfg.MODEL.VBM.ENABLE_MEMORY:
                enhanced_tokens = []
                for b in range(batch_size):
                    alpha_rgb = aux_dict['alpha_rgb'][b:b+1]
                    alpha_x = aux_dict['alpha_x'][b:b+1]
                    h_v = 0.5 * (alpha_rgb[:, -self.search_len:, 0] + alpha_x[:, -self.search_len:, 0])
                    seed_h = self._seed_heatmap(search_tokens[b:b+1], template_tokens[b:b+1], h_v)
                    seed_k = min(self.cfg.MODEL.VBM.APP_BRICKS, self.search_len)
                    seed_idx = torch.topk(seed_h, k=seed_k, dim=1).indices
                    seed_bricks = torch.gather(search_tokens[b:b+1], 1, seed_idx.unsqueeze(-1).expand(-1, -1, search_tokens.shape[-1]))
                    recent_delta = memory_bank[b].get_recent_delta(search_tokens.device)
                    if recent_delta is None:
                        recent_delta = torch.zeros((1, 4), device=search_tokens.device)
                    motion_q = self.motion_value.encode_motion(recent_delta)
                    prev_uncertainty = torch.full(
                        (1, 1),
                        1.0 - memory_bank[b].get_recent_confidence(),
                        device=gamma.device,
                        dtype=gamma.dtype,
                    )
                    valid_q = self.motion_value.encode_valid(torch.cat([gamma[b:b+1], prev_uncertainty], dim=1))
                    pos_ctx, neg_ctx = memory_bank[b].retrieve(seed_bricks.mean(dim=1), motion_q, valid_q,
                                                               self.cfg.MODEL.VBM.RETRIEVE_SHORT,
                                                               self.cfg.MODEL.VBM.RETRIEVE_LONG)
                    enhanced = self.retrieval_guidance(search_tokens[b:b+1], pos_ctx, neg_ctx)
                    enhanced_tokens.append(enhanced)
                search_tokens = torch.cat(enhanced_tokens, dim=0)

            head_out = self.forward_head(search_tokens)
            pred_boxes_item = head_out['pred_boxes']
            if 'score_map' in head_out and 'size_map' in head_out and 'offset_map' in head_out:
                response = head_out['score_map']
                pred_boxes_raw, best_score = self.box_head.cal_bbox(response, head_out['size_map'], head_out['offset_map'], return_score=True)
                best_score = best_score.view(-1)
                pred_xywh = pred_boxes_raw.view(-1, 4)
            else:
                pred_xywh = pred_boxes_item[:, 0]
                best_score = torch.ones(pred_xywh.shape[0], device=pred_xywh.device) * 0.5

            bricks = self._build_bricks(
                search_tokens=search_tokens,
                template_tokens=template_tokens,
                pred_bbox=pred_boxes_item,
                gamma=gamma,
                alpha_rgb=aux_dict['alpha_rgb'],
                alpha_x=aux_dict['alpha_x'],
                prev_bbox_xywh=current_prev_bbox,
                current_bbox_xywh=pred_xywh.detach(),
                best_score=best_score,
            )
            mem_losses.append(bricks['mem_aux'].unsqueeze(0))

            if self.cfg.MODEL.VBM.ENABLE_MEMORY:
                for b in range(batch_size):
                    memory_bank[b].update(
                        app=bricks['app'][b],
                        motion=bricks['motion'][b:b+1],
                        valid=bricks['valid'][b:b+1],
                        distractor=bricks['distractor'][b] if self.cfg.MODEL.VBM.ENABLE_DISTRACTOR else None,
                        confidence=float(best_score[b].item()),
                        valid_score=float(gamma[b].mean().item()),
                        delta_box=bricks['delta_box'][b:b+1],
                    )

            head_out['task_res'] = task_res_list[-1]
            head_out['modality_weights'] = gamma
            head_out['align_aux'] = align_losses[-1]
            head_out['mem_aux'] = mem_losses[-1]
            head_out['h_i'] = bricks['h_i']
            head_out['h_f'] = bricks['h_f']
            head_out['h_v'] = bricks['h_v']
            head_out['h_tar'] = bricks['h_tar']
            output_list.append(head_out)
            current_prev_bbox = pred_xywh.detach()

        out = self._flatten_outputs(output_list)
        out['task_res'] = torch.cat(task_res_list, dim=0)
        out['modality_weights'] = torch.cat(gamma_list, dim=0)
        out['align_aux'] = torch.cat(align_losses, dim=0).mean()
        out['mem_aux'] = torch.cat(mem_losses, dim=0).mean()
        if not training:
            out['memory_state'] = memory_bank
            out['prev_bbox'] = current_prev_bbox
        return out


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def build_cstrack_vbm(cfg, training=True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    pretrained_path = os.path.join(current_dir, '../../../resource/pretrained_models')
    if cfg.MODEL.PRETRAIN_FILE and training and ('CSTRACK' not in cfg.MODEL.PRETRAIN_FILE):
        pretrained = os.path.join(pretrained_path, cfg.MODEL.PRETRAIN_FILE)
    else:
        pretrained = ''

    if cfg.MODEL.BACKBONE.TYPE == 'hivit_base_adaptor':
        backbone = hivit_base(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    elif cfg.MODEL.BACKBONE.TYPE == 'itpn_base':
        backbone, _ = fast_itpn_base_3324_patch16_224(pretrained, drop_path_rate=cfg.TRAIN.DROP_PATH_RATE)
        hidden_dim = backbone.embed_dim
        patch_start_index = 1
    else:
        raise NotImplementedError

    backbone.finetune_track(cfg=cfg, patch_start_index=patch_start_index)
    box_head = build_box_head(cfg, hidden_dim)
    model = CSTRACK_VBM(backbone, box_head, cfg=cfg, aux_loss=False, head_type=cfg.MODEL.HEAD.TYPE)

    if cfg.MODEL.PRETRAINED_PATH and training:
        checkpoint = torch.load(cfg.MODEL.PRETRAINED_PATH, map_location='cpu')
        ckpt = checkpoint['net'] if 'net' in checkpoint else checkpoint
        missing_keys, unexpected_keys = model.load_state_dict(ckpt, strict=False)
        print('Load pretrained model from:', cfg.MODEL.PRETRAINED_PATH)
        if missing_keys:
            print('Missing keys:', missing_keys)
        if unexpected_keys:
            print('Unexpected keys:', unexpected_keys)
    return model
