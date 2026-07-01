from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
from lib.utils.heapmap_utils import generate_heatmap
from lib.utils.ce_utils import generate_bbox_mask
from lib.train.admin import multigpu
import torch.nn as nn
import torch.nn.functional as F


RGB_ONLY_DATASETS = {"lasot", "lasot_lang", "got10k", "tnl2k", "coco", "trackingnet", "vasttrack_test", "uav", "uavdt", "visdrone"}
THERMAL_DATASETS = {"lasher", "rgbt234", "vtuav"}
EVENT_DATASETS = {"visevent"}
DEPTH_DATASETS = {"depthtrack"}


class CSTrackVBMActor(BaseActor):
    def __init__(self, net, objective, loss_weight, settings, cfg):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.cfg = cfg
        self.bs = self.settings.batchsize
        self.task_cls_loss_fn = nn.CrossEntropyLoss()
        self.confidence_reg_loss = nn.MSELoss()
        self.balance_loss_fn = nn.MSELoss()

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    @staticmethod
    def fix_bn(m):
        if m.__class__.__name__.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        out_dict = self.forward_pass(data)
        loss, status = self.compute_losses(out_dict, data)
        return loss, status

    def forward_pass(self, data):
        template_list, search_list = [], []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1, *data['template_images'].shape[2:])
            template_list.append(template_img_i)
        for i in range(self.settings.num_search):
            search_img_i = data['search_images'][i].view(-1, *data['search_images'].shape[2:])
            search_list.append(search_img_i)

        bbox_mask_list = []
        for template_item in data['template_anno']:
            template_bbox = template_item * template_list[0].shape[2]
            bbox_mask = torch.zeros((template_list[0].shape[0], template_list[0].shape[2], template_list[0].shape[3]),
                                    device=template_list[0].device)
            bbox_mask = generate_bbox_mask(bbox_mask, template_bbox)
            patch = self.cfg.MODEL.BACKBONE.STRIDE
            bbox_mask = bbox_mask.unfold(1, patch, patch).unfold(2, patch, patch)
            bbox_mask = bbox_mask.mean(dim=(-1, -2)).view(bbox_mask.shape[0], -1).unsqueeze(-1)
            bbox_mask_list.append(bbox_mask)

        out_dict = self.net(template=template_list,
                            search=search_list,
                            soft_token_template_mask=bbox_mask_list,
                            training=True)
        return out_dict

    @staticmethod
    def _split_modalities(images: torch.Tensor):
        if images.shape[1] == 3:
            return images[:, :3], images[:, :3]
        if images.shape[1] >= 6:
            return images[:, :3], images[:, 3:6]
        raise ValueError(f"Unsupported channel count for modality split: {images.shape[1]}")

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=(-1, -2, -3)).clamp_min(1.0)
        return (x * mask).sum(dim=(-1, -2, -3)) / denom

    def _build_quality_masks(self, boxes: torch.Tensor, height: int, width: int, device: torch.device, dtype: torch.dtype):
        fg_mask = torch.zeros((boxes.shape[0], 1, height, width), device=device, dtype=dtype)
        bg_mask = torch.zeros_like(fg_mask)
        for idx, box in enumerate(boxes):
            x, y, w, h = box.clamp(0.0, 1.0).tolist()
            x0 = max(0, min(width - 1, int(x * width)))
            y0 = max(0, min(height - 1, int(y * height)))
            x1 = max(x0 + 1, min(width, int((x + w) * width + 0.999)))
            y1 = max(y0 + 1, min(height, int((y + h) * height + 0.999)))
            fg_mask[idx, 0, y0:y1, x0:x1] = 1.0

            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            bw = max(2.0, (x1 - x0) * 1.8)
            bh = max(2.0, (y1 - y0) * 1.8)
            ox0 = max(0, int(cx - 0.5 * bw))
            oy0 = max(0, int(cy - 0.5 * bh))
            ox1 = min(width, int(cx + 0.5 * bw + 0.999))
            oy1 = min(height, int(cy + 0.5 * bh + 0.999))
            bg_mask[idx, 0, oy0:oy1, ox0:ox1] = 1.0
            bg_mask[idx] = torch.clamp(bg_mask[idx] - fg_mask[idx], min=0.0)
            if bg_mask[idx].sum() < 1:
                bg_mask[idx] = 1.0 - fg_mask[idx]
        return fg_mask, bg_mask

    def _quality_score(self, modality: torch.Tensor, fg_mask: torch.Tensor, bg_mask: torch.Tensor) -> torch.Tensor:
        gray = modality.mean(dim=1, keepdim=True)
        grad_x = F.pad(torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]), (0, 1, 0, 0))
        grad_y = F.pad(torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]), (0, 0, 0, 1))
        grad = grad_x + grad_y

        fg_mean = self._masked_mean(gray, fg_mask)
        bg_mean = self._masked_mean(gray, bg_mask)
        fg_grad = self._masked_mean(grad, fg_mask)
        bg_grad = self._masked_mean(grad, bg_mask)
        fg_std = self._masked_mean(torch.abs(gray - fg_mean.view(-1, 1, 1, 1)), fg_mask)

        contrast = torch.abs(fg_mean - bg_mean)
        focus_ratio = fg_grad / (bg_grad + 1e-4)
        score = contrast + 0.5 * fg_grad + 0.25 * fg_std + 0.25 * focus_ratio
        return score.clamp_min(1e-4)

    def _expand_dataset_names(self, dataset_info, count: int):
        if isinstance(dataset_info, (list, tuple)):
            names = [str(item).lower() for item in dataset_info]
        else:
            names = [str(dataset_info).lower()]
        if len(names) == count:
            return names
        repeat = max(1, (count + len(names) - 1) // len(names))
        return (names * repeat)[:count]

    def _compute_reliability_targets(self, gt_dict, modality_weights: torch.Tensor) -> torch.Tensor:
        search_images = gt_dict['search_images'].view(-1, *gt_dict['search_images'].shape[2:]).to(modality_weights.device)
        gt_bbox = gt_dict['search_anno'].view(-1, 4).to(modality_weights.device)
        rgb, aux = self._split_modalities(search_images)
        _, _, height, width = rgb.shape
        fg_mask, bg_mask = self._build_quality_masks(gt_bbox, height, width, modality_weights.device, search_images.dtype)

        rgb_score = self._quality_score(rgb, fg_mask, bg_mask)
        aux_score = self._quality_score(aux, fg_mask, bg_mask)
        score_stack = torch.stack([rgb_score, aux_score], dim=1)

        temperature = getattr(self.cfg.TRAIN, 'RELIABILITY_TEMPERATURE', 4.0)
        smooth = getattr(self.cfg.TRAIN, 'RELIABILITY_SMOOTH', 0.15)
        targets = F.softmax(score_stack * temperature, dim=1)
        targets = smooth * torch.full_like(targets, 0.5) + (1.0 - smooth) * targets

        dataset_names = self._expand_dataset_names(gt_dict['dataset'], targets.shape[0])
        for idx, name in enumerate(dataset_names):
            if name in RGB_ONLY_DATASETS:
                targets[idx] = 0.5
        return targets

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        gt_bbox = gt_dict['search_anno'].view(-1, 4)
        gts = gt_bbox.unsqueeze(0)
        gt_gaussian_maps = generate_heatmap(gts, self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)

        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError('Network outputs is NAN! Stop Training')
        num_queries = pred_boxes.size(1)
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0, max=1.0)
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)
        except Exception:
            giou_loss = torch.tensor(0.0, device=pred_boxes_vec.device)
            iou = torch.zeros(pred_boxes_vec.shape[0], device=pred_boxes_vec.device)
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)

        task_res = pred_dict['task_res']
        dataset_infor = gt_dict['dataset']
        targets = []
        for item in dataset_infor:
            item = item.lower()
            if item in RGB_ONLY_DATASETS:
                targets.append(0)
            elif item in THERMAL_DATASETS:
                targets.append(1)
            elif item in EVENT_DATASETS:
                targets.append(2)
            elif item in DEPTH_DATASETS:
                targets.append(3)
            else:
                targets.append(0)
        targets = torch.tensor(targets, device=task_res.device).repeat(self.settings.num_search)
        task_cls_loss = self.task_cls_loss_fn(task_res, targets)

        confidence_pred = pred_dict['confidence_pred'].squeeze(1)
        confidence_loss = self.confidence_reg_loss(confidence_pred.float(), iou.float())

        modality_weights = pred_dict['modality_weights']
        reliability_targets = self._compute_reliability_targets(gt_dict, modality_weights).to(modality_weights.dtype)
        reliability_balance_loss = (
            F.kl_div(torch.log(modality_weights.clamp_min(1e-6)), reliability_targets, reduction='batchmean')
            + 0.5 * self.balance_loss_fn(modality_weights, reliability_targets)
        )

        align_aux = pred_dict.get('align_aux', torch.tensor(0.0, device=modality_weights.device))
        mem_aux = pred_dict.get('mem_aux', torch.tensor(0.0, device=modality_weights.device))

        temporal_smooth_loss = torch.tensor(0.0, device=modality_weights.device)
        if self.settings.num_search > 1:
            pred_seq = pred_dict['pred_boxes'][:, 0, :].view(self.settings.num_search, -1, 4)
            gt_seq = gt_dict['search_anno'].view(self.settings.num_search, -1, 4)
            pred_delta = pred_seq[1:] - pred_seq[:-1]
            gt_delta = gt_seq[1:] - gt_seq[:-1]
            temporal_smooth_loss = torch.abs(pred_delta - gt_delta).mean()

        loss = (
            self.loss_weight['giou'] * giou_loss
            + self.loss_weight['l1'] * l1_loss
            + self.loss_weight['focal'] * location_loss
            + task_cls_loss
            + confidence_loss
            + self.loss_weight.get('reliability', 0.0) * reliability_balance_loss
            + self.loss_weight.get('align', 0.0) * align_aux
            + self.loss_weight.get('memory', 0.0) * mem_aux
            + self.loss_weight.get('temporal', 0.0) * temporal_smooth_loss
        )

        if return_status:
            mean_iou = iou.detach().mean()
            status = {
                'Loss/total': loss.item(),
                'Loss/giou': giou_loss.item(),
                'Loss/l1': l1_loss.item(),
                'Loss/location': location_loss.item(),
                'Loss/task_cls_loss': task_cls_loss.item(),
                'Loss/reliability_balance': reliability_balance_loss.item(),
                'Loss/align_aux': float(align_aux.item()) if torch.is_tensor(align_aux) else float(align_aux),
                'Loss/mem_aux': float(mem_aux.item()) if torch.is_tensor(mem_aux) else float(mem_aux),
                'Loss/temporal_smooth': temporal_smooth_loss.item(),
                'IoU': mean_iou.item(),
            }
            return loss, status
        return loss
