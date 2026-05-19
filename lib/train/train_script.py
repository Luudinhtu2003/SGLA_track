import os
# loss function related
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
# train pipeline related
from lib.train.trainers import LTRTrainer
# distributed training related
from torch.nn.parallel import DistributedDataParallel as DDP
# some more advanced functions
from .base_functions import *
# network related

import torch

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
from lib.models.sglatrack import build_sglatrack
# forward propagation related
from lib.train.actors import sglatrackActor
# for import modules
import importlib

from ..utils.focal_loss import FocalLoss


# def run(settings):
#     settings.description = 'Training script for STARK-S, STARK-ST stage1, and STARK-ST stage2'

#     # update the default configs with config file
#     if not os.path.exists(settings.cfg_file):
#         raise ValueError("%s doesn't exist." % settings.cfg_file)
#     config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
#     cfg = config_module.cfg
#     config_module.update_config_from_file(settings.cfg_file)
#     if settings.local_rank in [-1, 0]:
#         print("New configuration is shown below.")
#         for key in cfg.keys():
#             print("%s configuration:" % key, cfg[key])
#             print('\n')

#     # update settings based on cfg
#     update_settings(settings, cfg)

#     # Record the training log
#     log_dir = os.path.join(settings.save_dir, 'logs')
#     if settings.local_rank in [-1, 0]:
#         if not os.path.exists(log_dir):
#             os.makedirs(log_dir)
#     settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

#     # Build dataloaders
#     loader_train, loader_val = build_dataloaders(cfg, settings)

#     if "RepVGG" in cfg.MODEL.BACKBONE.TYPE or "swin" in cfg.MODEL.BACKBONE.TYPE or "LightTrack" in cfg.MODEL.BACKBONE.TYPE:
#         cfg.ckpt_dir = settings.save_dir

#     # Create network
#     if settings.script_name == "sglatrack":
#         net = build_sglatrack(cfg)
#     else:
#         raise ValueError("illegal script name")

#     # wrap networks to distributed one
#     net.cuda()
#     if settings.local_rank != -1:
#         # net = torch.nn.SyncBatchNorm.convert_sync_batchnorm(net)  # add syncBN converter
#         net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
#         settings.device = torch.device("cuda:%d" % settings.local_rank)
#     else:
#         settings.device = torch.device("cuda:0")
#     settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
#     settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
#     settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")
#     # Loss functions and Actors
#     if settings.script_name == "sglatrack":
#         focal_loss = FocalLoss()
#         objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss()}
#         loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0 , 'cos':0.2}
#         actor = sglatrackActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)
#     else:
#         raise ValueError("illegal script name")

#     # if cfg.TRAIN.DEEP_SUPERVISION:
#     #     raise ValueError("Deep supervision is not supported now.")

#     # Optimizer, parameters, and learning rates
#     optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg)
#     use_amp = getattr(cfg.TRAIN, "AMP", False)
#     trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler, use_amp=use_amp)

#     # train process
#     trainer.train(cfg.TRAIN.EPOCH, load_latest=True, fail_safe=True)
import os
# loss function related
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
# train pipeline related
from lib.train.trainers import LTRTrainer
# distributed training related
from torch.nn.parallel import DistributedDataParallel as DDP
# some more advanced functions
from .base_functions import *
# network related
from lib.models.sglatrack import build_sglatrack
# forward propagation related
from lib.train.actors import sglatrackActor
# for import modules
import importlib

from ..utils.focal_loss import FocalLoss


class ONNXWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, template, search):
        out = self.model.forward_test(template, search)

        # chọn tensor output cần export
        if isinstance(out, dict):
            return (
                out["pred_boxes"],
                out["score_map"],
                out["size_map"],
                out["offset_map"],)

        return out


def run(settings):

    # =========================
    # Load config
    # =========================
    if not os.path.exists(settings.cfg_file):
        raise ValueError(f"{settings.cfg_file} doesn't exist.")

    config_module = importlib.import_module(
        f"lib.config.{settings.script_name}.config"
    )

    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)

    update_settings(settings, cfg)

    # =========================
    # Build model
    # =========================
    if settings.script_name == "sglatrack":
        net = build_sglatrack(cfg)
    else:
        raise ValueError("illegal script name")

    # =========================
    # Load checkpoint
    # =========================
    checkpoint_path = r"F:\My_workspace\SGLATrack_copy\results\train\sglatrackdeit_distilled\sglatrack_ep0297.pth.tar"

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if "net" in checkpoint:
        net.load_state_dict(checkpoint["net"], strict=False)
    else:
        net.load_state_dict(checkpoint, strict=False)

    net.eval()
    net.cuda()

    # =========================
    # Wrapper
    # =========================
    wrapper = ONNXWrapper(net).cuda().eval()

    # =========================
    # Dummy input
    # =========================
    template_size = cfg.TEST.TEMPLATE_SIZE
    search_size = cfg.TEST.SEARCH_SIZE

    template = torch.randn(
        1, 3, template_size, template_size
    ).cuda()

    search = torch.randn(
        1, 3, search_size, search_size
    ).cuda()

    # =========================
    # Export ONNX
    # =========================
    output_path = "sglatrack_op10.onnx"

    with torch.no_grad():

        # torch.onnx.export(
        #     wrapper,
        #     (template, search),
        #     output_path,
        #     opset_version=14,
        #     input_names=["template", "search"],
        #     output_names=["pred_boxes", "score_map", "size_map", "offset_map"],
        #     dynamic_axes={
        #         "template":   {0: "batch"},
        #         "search":     {0: "batch"},
        #         "pred_boxes": {0: "batch"},
        #         "score_map":  {0: "batch"},
        #         "size_map":   {0: "batch"},
        #         "offset_map": {0: "batch"},
        #     }
        # )
        torch.onnx.export(
            wrapper,
            (template, search),
            output_path,

            opset_version=10,

            input_names=["template", "search"],

            output_names=[
                "pred_boxes",
                "score_map",
                "size_map",
                "offset_map"
            ],

            do_constant_folding=True
        )
    print(f"ONNX model exported to: {output_path}")
