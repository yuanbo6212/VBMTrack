class EnvironmentSettings:
    def __init__(self):
        project_root = "/path/to/project"
        data_root = "/path/to/data"

        self.workspace_dir = project_root
        self.tensorboard_dir = f"{project_root}/tensorboard"
        self.pretrained_networks = f"{project_root}/resource/pretrained_models"

        self.lasot_dir = f"{data_root}/lasot"
        self.got10k_dir = f"{data_root}/got10k"
        self.lasot_lmdb_dir = f"{data_root}/lasot_lmdb"
        self.got10k_lmdb_dir = f"{data_root}/got10k_lmdb"
        self.trackingnet_dir = f"{data_root}/trackingnet"
        self.trackingnet_lmdb_dir = f"{data_root}/trackingnet_lmdb"
        self.coco_dir = f"{data_root}/coco"
        self.coco_lmdb_dir = f"{data_root}/coco_lmdb"
        self.imagenet1k_dir = f"{data_root}/imagenet1k"
        self.imagenet22k_dir = f"{data_root}/imagenet22k"
        self.imagenet_dir = f"{data_root}/imagenet"
        self.imagenet_lmdb_dir = f"{data_root}/imagenet_lmdb"

        self.depthtrack_dir = f"{data_root}/depthtrack"
        self.lasher_dir = f"{data_root}/lasher/TrainingSet/trainingset"
        self.vtuav_dir = f"{data_root}/VTUAV/processed"
        self.vtuav_train_st_dir = f"{data_root}/VTUAV/processed/train_ST"
        self.vtuav_train_lt_dir = f"{data_root}/VTUAV/processed/train_LT"
        self.visevent_dir = f"{data_root}/visevent"
        self.tnl2k_dir = f"{data_root}/tnl2k"
