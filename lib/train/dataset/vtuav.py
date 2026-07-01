import os
import random
import re
from collections import OrderedDict

import numpy as np
import pandas
import torch

from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings
from lib.train.dataset.depth_utils import get_x_frame


IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


class VTUAV(BaseVideoDataset):
    """VTUAV dataset for RGB-T UAV tracking training."""

    def __init__(self, root=None, split='train_ST', dtype='rgbrgb', seq_ids=None, data_fraction=None,
                 multi_modal_vision=False, multi_modal_language=False):
        env = env_settings()
        if root is None:
            if split == 'train_ST':
                root = getattr(env, 'vtuav_train_st_dir', '')
            elif split == 'train_LT':
                root = getattr(env, 'vtuav_train_lt_dir', '')
            else:
                raise ValueError(f'Unsupported VTUAV split: {split}')

        if not root:
            raise ValueError(f'VTUAV root is empty for split={split}. Please set it in lib/train/admin/local.py')

        super().__init__('VTUAV', root)
        self.dtype = dtype
        self.split = split
        self.multi_modal_vision = multi_modal_vision
        self.multi_modal_language = multi_modal_language

        self.frame_path_cache = {}
        self.sequence_len_cache = {}
        self.warned_messages = set()
        self.warning_counts = {'frame_mismatch': 0, 'anno_mismatch': 0, 'sparse_anno': 0}
        self.warning_limit = 3

        self.sequence_list = self._build_sequence_list()

        if seq_ids is None:
            seq_ids = list(range(len(self.sequence_list)))

        self.sequence_list = [self.sequence_list[i] for i in seq_ids]

        if data_fraction is not None:
            keep = max(1, int(len(self.sequence_list) * data_fraction))
            self.sequence_list = random.sample(self.sequence_list, keep)

    def get_name(self):
        return 'vtuav'

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def _warn_once(self, message, category=None):
        if message in self.warned_messages:
            return

        if category is not None:
            count = self.warning_counts.get(category, 0)
            if count >= self.warning_limit:
                if count == self.warning_limit:
                    print(f'VTUAV {category} warnings are suppressed after {self.warning_limit} sequences.')
                self.warning_counts[category] = count + 1
                self.warned_messages.add(message)
                return
            self.warning_counts[category] = count + 1

        if message not in self.warned_messages:
            print(message)
            self.warned_messages.add(message)

    def _build_sequence_list(self):
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f'VTUAV root not found: {self.root}')

        sequence_list = [
            name for name in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, name))
        ]
        sequence_list.sort()

        if not sequence_list:
            raise FileNotFoundError(f'No VTUAV sequences found under: {self.root}')

        return sequence_list

    def _read_bb_anno(self, seq_path):
        anno_path = None
        for name in ('rgb.txt', 'ir.txt'):
            candidate = os.path.join(seq_path, name)
            if os.path.isfile(candidate):
                anno_path = candidate
                break

        if anno_path is None:
            raise FileNotFoundError(f'No VTUAV annotation file found in: {seq_path}')

        gt = pandas.read_csv(
            anno_path,
            sep=r'[\s,]+',
            header=None,
            engine='python',
            dtype=np.float32,
            na_filter=False,
        ).values

        if gt.ndim != 2 or gt.shape[1] < 4:
            raise ValueError(f'Invalid VTUAV annotation format: {anno_path}')

        return torch.tensor(gt[:, :4])

    def _get_sequence_path(self, seq_id):
        return os.path.join(self.root, self.sequence_list[seq_id])

    def _build_frame_cache(self, seq_path):
        rgb_dir = os.path.join(seq_path, 'rgb')
        ir_dir = os.path.join(seq_path, 'ir')

        if not os.path.isdir(rgb_dir):
            raise FileNotFoundError(f'VTUAV rgb directory not found: {rgb_dir}')
        if not os.path.isdir(ir_dir):
            raise FileNotFoundError(f'VTUAV ir directory not found: {ir_dir}')

        rgb_list = sorted([
            os.path.join(rgb_dir, name)
            for name in os.listdir(rgb_dir)
            if os.path.splitext(name)[1].lower() in IMG_EXTENSIONS
        ])
        ir_list = sorted([
            os.path.join(ir_dir, name)
            for name in os.listdir(ir_dir)
            if os.path.splitext(name)[1].lower() in IMG_EXTENSIONS
        ])

        if not rgb_list:
            raise FileNotFoundError(f'No RGB frames found in: {rgb_dir}')
        if not ir_list:
            raise FileNotFoundError(f'No IR frames found in: {ir_dir}')

        if len(rgb_list) != len(ir_list):
            usable = min(len(rgb_list), len(ir_list))
            self._warn_once(
                f'VTUAV frame mismatch: {os.path.basename(seq_path)} rgb={len(rgb_list)} ir={len(ir_list)} -> use {usable}.',
                category='frame_mismatch'
            )
            rgb_list = rgb_list[:usable]
            ir_list = ir_list[:usable]

        self.frame_path_cache[seq_path] = (rgb_list, ir_list)
        self.sequence_len_cache[seq_path] = len(rgb_list)

    def _align_frames_to_annotation(self, seq_path, anno_len):
        rgb_list, ir_list = self.frame_path_cache[seq_path]
        frame_count = len(rgb_list)

        if anno_len == frame_count:
            return

        if anno_len <= 0:
            raise ValueError(f'Empty VTUAV annotation in: {seq_path}')

        if frame_count > anno_len * 1.5:
            # Some VTUAV-LT folders contain dense frames but sparse annotations.
            # Uniformly sample the frame timeline instead of pairing annotations
            # with only the first few frames, which would poison fine-tuning.
            indices = np.linspace(0, frame_count - 1, anno_len).round().astype(np.int64)
            indices = np.clip(indices, 0, frame_count - 1)
            self.frame_path_cache[seq_path] = (
                [rgb_list[int(i)] for i in indices],
                [ir_list[int(i)] for i in indices],
            )
            self.sequence_len_cache[seq_path] = anno_len
            self._warn_once(
                f'VTUAV sparse anno alignment: {os.path.basename(seq_path)} anno={anno_len} paired_frames={frame_count} -> uniformly sample {anno_len} frames.',
                category='sparse_anno'
            )
            return

        usable = min(anno_len, frame_count)
        self.frame_path_cache[seq_path] = (rgb_list[:usable], ir_list[:usable])
        self.sequence_len_cache[seq_path] = usable
        self._warn_once(
            f'VTUAV anno mismatch: {os.path.basename(seq_path)} anno={anno_len} paired_frames={frame_count} -> use {usable}.',
            category='anno_mismatch'
        )

    def _get_frame_path(self, seq_path, frame_id):
        if seq_path not in self.frame_path_cache:
            self._build_frame_cache(seq_path)

        rgb_list, ir_list = self.frame_path_cache[seq_path]
        return rgb_list[frame_id], ir_list[frame_id]

    def get_sequence_info(self, seq_id):
        seq_path = self._get_sequence_path(seq_id)
        if seq_path not in self.frame_path_cache:
            self._build_frame_cache(seq_path)

        bbox = self._read_bb_anno(seq_path)
        self._align_frames_to_annotation(seq_path, len(bbox))
        frame_count = self.sequence_len_cache[seq_path]

        if len(bbox) != frame_count:
            bbox = bbox[:frame_count]

        valid = (bbox[:, 2] > 1.0) & (bbox[:, 3] > 1.0)
        visible = valid.clone().byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frame(self, seq_path, frame_id):
        rgb_frame_path, ir_frame_path = self._get_frame_path(seq_path, frame_id)
        return get_x_frame(rgb_frame_path, ir_frame_path, dtype=self.dtype)

    def _get_class_name(self, seq_name):
        stripped = re.sub(r'^(train|test)_(LT|ST)_\d+_', '', seq_name)
        parts = stripped.split('_')
        return parts[0] if parts else None

    def get_class_name(self, seq_id):
        return self._get_class_name(self.sequence_list[seq_id])

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq_path = self._get_sequence_path(seq_id)

        frame_list = [self._get_frame(seq_path, f_id) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        object_meta = OrderedDict({
            'object_class_name': self.get_class_name(seq_id),
            'motion_class': self.split,
            'major_class': 'uav',
            'root_class': 'uav',
            'motion_adverb': None
        })

        return frame_list, anno_frames, object_meta
