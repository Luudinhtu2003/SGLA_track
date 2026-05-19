class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = 'F:\My_workspace\SGLATrack'    # Base directory for saving network checkpoints.
        self.tensorboard_dir = 'F:\My_workspace\SGLATrack\tensorboard'    # Directory for tensorboard files.
        self.pretrained_networks = 'F:\My_workspace\SGLATrack\pretrained_networks'
        self.lasot_dir = 'F:\My_workspace\SGLATrack\data\lasot'
        self.got10k_dir = 'F:\My_workspace\SGLATrack\data\got10k/train'
        self.got10k_val_dir = 'F:\My_workspace\SGLATrack\data\got10k/val'
        self.lasot_lmdb_dir = 'F:\My_workspace\SGLATrack\data\lasot_lmdb'
        self.got10k_lmdb_dir = 'F:\My_workspace\SGLATrack\data\got10k_lmdb'
        self.trackingnet_dir = 'F:\My_workspace\SGLATrack\data\trackingnet'
        self.trackingnet_lmdb_dir = 'F:\My_workspace\SGLATrack\data\trackingnet_lmdb'
        self.coco_dir = 'F:\My_workspace\SGLATrack\data\coco'
        self.coco_lmdb_dir = 'F:\My_workspace\SGLATrack\data\coco_lmdb'
        self.lvis_dir = ''
        self.sbd_dir = ''
        self.imagenet_dir = 'F:\My_workspace\SGLATrack\data\vid'
        self.imagenet_lmdb_dir = 'F:\My_workspace\SGLATrack\data\vid_lmdb'
        self.imagenetdet_dir = ''
        self.ecssd_dir = ''
        self.hkuis_dir = ''
        self.msra10k_dir = ''
        self.davis_dir = ''
        self.youtubevos_dir = ''
