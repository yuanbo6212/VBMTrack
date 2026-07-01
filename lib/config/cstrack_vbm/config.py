from easydict import EasyDict as edict
import yaml

cfg = edict()

cfg.MODEL = edict()
cfg.MODEL.HIDDEN_DIM = 512
cfg.MODEL.PRETRAIN_FILE = ""
cfg.MODEL.PRETRAINED_PATH = ""

cfg.MODEL.BACKBONE = edict()
cfg.MODEL.BACKBONE.TYPE = "itpn_base"
cfg.MODEL.BACKBONE.STRIDE = 16
cfg.MODEL.BACKBONE.MID_PE = False
cfg.MODEL.BACKBONE.SEP_SEG = False
cfg.MODEL.BACKBONE.CAT_MODE = 'direct'
cfg.MODEL.BACKBONE.MERGE_LAYER = 0
cfg.MODEL.BACKBONE.ADD_CLS_TOKEN = False
cfg.MODEL.BACKBONE.CLS_TOKEN_USE_MODE = 'ignore'

cfg.MODEL.HEAD = edict()
cfg.MODEL.HEAD.TYPE = "CENTER"
cfg.MODEL.HEAD.NUM_CHANNELS = 256

cfg.MODEL.VBM = edict()
cfg.MODEL.VBM.ENABLE_RELIABILITY = True
cfg.MODEL.VBM.ENABLE_ALIGNMENT = True
cfg.MODEL.VBM.ENABLE_MEMORY = True
cfg.MODEL.VBM.ENABLE_LONGTERM = True
cfg.MODEL.VBM.ENABLE_DISTRACTOR = True
cfg.MODEL.VBM.QUERY_TOKENS = 4
cfg.MODEL.VBM.ATTN_HEADS = 8
cfg.MODEL.VBM.APP_BRICKS = 8
cfg.MODEL.VBM.DIST_BRICKS = 4
cfg.MODEL.VBM.SHORT_TERM_LEN = 4
cfg.MODEL.VBM.LONG_TERM_LEN = 16
cfg.MODEL.VBM.RETRIEVE_SHORT = 3
cfg.MODEL.VBM.RETRIEVE_LONG = 2
cfg.MODEL.VBM.NEG_SUPPRESS = 0.35
cfg.MODEL.VBM.LONGTERM_CONF_THR = 0.70
cfg.MODEL.VBM.LONGTERM_NOVELTY_THR = 0.20
cfg.MODEL.VBM.LONGTERM_VALID_THR = 0.55
cfg.MODEL.VBM.HEATMAP_W_I = 0.40
cfg.MODEL.VBM.HEATMAP_W_F = 0.40
cfg.MODEL.VBM.HEATMAP_W_V = 0.20
cfg.MODEL.VBM.MEMORY_MARGIN = 0.25
cfg.MODEL.VBM.MEMORY_SEP_WEIGHT = 0.10

cfg.TRAIN = edict()
cfg.TRAIN.LR = 0.0001
cfg.TRAIN.WEIGHT_DECAY = 0.0001
cfg.TRAIN.AMP = False
cfg.TRAIN.EPOCH = 50
cfg.TRAIN.LR_DROP_EPOCH = 40
cfg.TRAIN.BATCH_SIZE = 10
cfg.TRAIN.NUM_WORKER = 8
cfg.TRAIN.OPTIMIZER = "ADAMW"
cfg.TRAIN.ENCODER_MULTIPLIER = 0.1
cfg.TRAIN.FREEZE_BACKBONE = False
cfg.TRAIN.CE_WEIGHT = 1.0
cfg.TRAIN.GIOU_WEIGHT = 2.0
cfg.TRAIN.L1_WEIGHT = 5.0
cfg.TRAIN.RELIABILITY_WEIGHT = 0.20
cfg.TRAIN.ALIGN_WEIGHT = 0.20
cfg.TRAIN.MEMORY_WEIGHT = 0.10
cfg.TRAIN.TEMPORAL_WEIGHT = 0.10
cfg.TRAIN.RELIABILITY_TEMPERATURE = 4.0
cfg.TRAIN.RELIABILITY_SMOOTH = 0.15
cfg.TRAIN.PRINT_INTERVAL = 50
cfg.TRAIN.GRAD_CLIP_NORM = 0.1
cfg.TRAIN.FIX_BN = False
cfg.TRAIN.BACKBONE_MULTIPLIER = 0.1
cfg.TRAIN.DROP_PATH_RATE = 0.1
cfg.TRAIN.SCHEDULER = edict()
cfg.TRAIN.SCHEDULER.TYPE = "step"
cfg.TRAIN.SCHEDULER.DECAY_RATE = 0.1

cfg.DATA = edict()
cfg.DATA.MEAN = [0.485, 0.456, 0.406]
cfg.DATA.STD = [0.229, 0.224, 0.225]
cfg.DATA.MAX_SAMPLE_INTERVAL = 400
cfg.DATA.SAMPLER_MODE = "order"
cfg.DATA.LOADER = "tracking"
cfg.DATA.SEQ_FORMAT = "xywh"
cfg.DATA.MULTI_MODAL_VISION = True
cfg.DATA.MULTI_MODAL_LANGUAGE = False
cfg.DATA.XTYPE = 'rgbrgb'

cfg.DATA.TRAIN = edict()
cfg.DATA.TRAIN.DATASETS_NAME = ["LASOT", "GOT10K_vottrain", "TRACKINGNET", "VastTrack", "TNL2K_train", "COCO17", "LasHeR_train", "DepthTrack_train", "VisEvent"]
cfg.DATA.TRAIN.DATASETS_RATIO = [2, 2, 2, 2, 2, 2, 1, 1, 1]
cfg.DATA.TRAIN.SAMPLE_PER_EPOCH = 30000

cfg.DATA.SEARCH = edict()
cfg.DATA.SEARCH.NUMBER = 6
cfg.DATA.SEARCH.SIZE = 256
cfg.DATA.SEARCH.FACTOR = 4.0
cfg.DATA.SEARCH.CENTER_JITTER = 3.5
cfg.DATA.SEARCH.SCALE_JITTER = 0.5

cfg.DATA.TEMPLATE = edict()
cfg.DATA.TEMPLATE.NUMBER = 2
cfg.DATA.TEMPLATE.SIZE = 128
cfg.DATA.TEMPLATE.FACTOR = 2.0
cfg.DATA.TEMPLATE.CENTER_JITTER = 0
cfg.DATA.TEMPLATE.SCALE_JITTER = 0

cfg.TEST = edict()
cfg.TEST.TEMPLATE_FACTOR = 2.0
cfg.TEST.TEMPLATE_SIZE = 128
cfg.TEST.SEARCH_FACTOR = 4.0
cfg.TEST.SEARCH_SIZE = 256
cfg.TEST.EPOCH = 50
cfg.TEST.WINDOW = True
cfg.TEST.NUM_TEMPLATES = 2
cfg.TEST.UPDATE_INTERVALS = edict()
cfg.TEST.UPDATE_INTERVALS.DEFAULT = 25
cfg.TEST.UPDATE_INTERVALS.LASHER = 20
cfg.TEST.UPDATE_INTERVALS.RGBT234 = 15
cfg.TEST.UPDATE_INTERVALS.VTUAV = 10
cfg.TEST.UPDATE_INTERVALS.UAV = 20
cfg.TEST.MULTI_MODAL_VISION = edict()
cfg.TEST.MULTI_MODAL_VISION.DEFAULT = True
cfg.TEST.MULTI_MODAL_VISION.DEPTHTRACK = True
cfg.TEST.MULTI_MODAL_VISION.LASHER = True
cfg.TEST.MULTI_MODAL_VISION.VISEVENT = True
cfg.TEST.MULTI_MODAL_VISION.RGBT234 = True
cfg.TEST.MULTI_MODAL_VISION.VTUAV = True
cfg.TEST.MULTI_MODAL_VISION.UAV = True
cfg.TEST.UPDATE_THRESHOLD = edict()
cfg.TEST.UPDATE_THRESHOLD.DEFAULT = 0.45
cfg.TEST.UPDATE_THRESHOLD.DEPTHTRACK = 0.70
cfg.TEST.UPDATE_THRESHOLD.VISEVENT = 0.70
cfg.TEST.UPDATE_THRESHOLD.LASHER = 0.42
cfg.TEST.UPDATE_THRESHOLD.RGBT234 = 0.40
cfg.TEST.UPDATE_THRESHOLD.VTUAV = 0.35
cfg.TEST.UPDATE_THRESHOLD.UAV = 0.40


def _edict2dict(dest_dict, src_edict):
    if isinstance(dest_dict, dict) and isinstance(src_edict, dict):
        for k, v in src_edict.items():
            if not isinstance(v, edict):
                dest_dict[k] = v
            else:
                dest_dict[k] = {}
                _edict2dict(dest_dict[k], v)


def gen_config(config_file):
    cfg_dict = {}
    _edict2dict(cfg_dict, cfg)
    with open(config_file, 'w') as f:
        yaml.dump(cfg_dict, f, default_flow_style=False)


def _update_config(base_cfg, exp_cfg):
    if isinstance(base_cfg, dict) and isinstance(exp_cfg, edict):
        for k, v in exp_cfg.items():
            if k in base_cfg:
                if not isinstance(v, dict):
                    base_cfg[k] = v
                else:
                    _update_config(base_cfg[k], v)
            else:
                raise ValueError(f"{k} not exist in config.py")


def update_config_from_file(filename):
    with open(filename) as f:
        exp_config = edict(yaml.safe_load(f))
        _update_config(cfg, exp_config)
