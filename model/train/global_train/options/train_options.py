# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from pathlib import Path

from model.stages.global_restore.options.base_options import BaseOptions

_MODEL_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CHECKPOINTS = _MODEL_ROOT / "checkpoints" / "global" / "restoration"
_DEFAULT_DATAROOT = _MODEL_ROOT / "datasets" / "global"


class TrainOptions(BaseOptions):
    def initialize(self):
        BaseOptions.initialize(self)
        self.parser.add_argument(
            "--display_freq",
            type=int,
            default=100,
            help="frequency of showing training results on screen",
        )
        self.parser.add_argument(
            "--print_freq",
            type=int,
            default=100,
            help="frequency of showing training results on console",
        )
        self.parser.add_argument(
            "--save_latest_freq",
            type=int,
            default=10000,
            help="frequency of saving the latest results",
        )
        self.parser.add_argument(
            "--save_epoch_freq",
            type=int,
            default=1,
            help="frequency of saving checkpoints at the end of epochs",
        )
        self.parser.add_argument(
            "--no_html",
            action="store_true",
            help="do not save intermediate training results to [opt.checkpoints_dir]/[opt.name]/web/",
        )
        self.parser.add_argument(
            "--debug",
            action="store_true",
            help="only do one epoch and displays at each iteration",
        )
        self.parser.add_argument(
            "--continue_train",
            action="store_true",
            help="continue training: load the latest model",
        )
        self.parser.add_argument(
            "--which_epoch",
            type=str,
            default="latest",
            help="which epoch to load? set to latest to use latest cached model",
        )
        self.parser.add_argument(
            "--phase", type=str, default="train", help="train, val, test, etc"
        )
        self.parser.add_argument(
            "--niter",
            type=int,
            default=100,
            help="# of iter at starting learning rate",
        )
        self.parser.add_argument(
            "--niter_decay",
            type=int,
            default=100,
            help="# of iter to linearly decay learning rate to zero",
        )
        self.parser.add_argument(
            "--beta1", type=float, default=0.5, help="momentum term of adam"
        )
        self.parser.add_argument(
            "--lr", type=float, default=0.0002, help="initial learning rate for adam"
        )
        self.parser.add_argument(
            "--training_dataset",
            type=str,
            default="",
            help="training use which dataset",
        )
        self.parser.add_argument(
            "--num_D", type=int, default=2, help="number of discriminators to use"
        )
        self.parser.add_argument(
            "--n_layers_D",
            type=int,
            default=3,
            help="only used if which_model_netD==n_layers",
        )
        self.parser.add_argument(
            "--ndf",
            type=int,
            default=64,
            help="# of discrim filters in first conv layer",
        )
        self.parser.add_argument(
            "--lambda_feat",
            type=float,
            default=10.0,
            help="weight for feature matching loss",
        )
        self.parser.add_argument("--l2_feat", type=float, help="weight for feature mapping loss")
        self.parser.add_argument(
            "--use_l1_feat", action="store_true", help="use l1 for feat mapping"
        )
        self.parser.add_argument(
            "--no_ganFeat_loss",
            action="store_true",
            help="if specified, do *not* use discriminator feature matching loss",
        )
        self.parser.add_argument(
            "--no_vgg_loss",
            action="store_true",
            help="if specified, do *not* use VGG feature matching loss",
        )
        self.parser.add_argument(
            "--no_lsgan",
            action="store_true",
            help="do *not* use least square GAN, if false, use vanilla GAN",
        )
        self.parser.add_argument(
            "--gan_type", type=str, default="lsgan", help="Choose the loss type of GAN"
        )
        self.parser.add_argument(
            "--pool_size",
            type=int,
            default=0,
            help="the size of image buffer that stores previously generated images",
        )
        self.parser.add_argument(
            "--norm_D",
            type=str,
            default="spectralinstance",
            help="instance normalization or batch normalization",
        )
        self.parser.add_argument(
            "--init_D",
            type=str,
            default="xavier",
            help="normal|xavier|xavier_uniform|kaiming|orthogonal|none",
        )
        self.parser.add_argument("--no_TTUR", action="store_true", help="No TTUR")
        self.parser.add_argument(
            "--start_epoch",
            type=int,
            default=-1,
            help="write the start_epoch of iter.txt into this parameter",
        )
        self.parser.add_argument(
            "--no_degradation",
            action="store_true",
            help="when train the mapping, enable this parameter --> no degradation will be added into clean image",
        )
        self.parser.add_argument(
            "--no_load_VAE",
            action="store_true",
            help="when train the mapping, enable this parameter --> random initialize the encoder an decoder",
        )
        self.parser.add_argument(
            "--use_v2_degradation",
            action="store_true",
            help="enable this parameter --> 4 kinds of degradations will be used to synthesize corruption",
        )
        self.parser.add_argument("--use_vae_which_epoch", type=str, default="200")
        self.parser.add_argument("--use_focal_loss", action="store_true")
        self.parser.add_argument(
            "--mask_need_scale",
            action="store_true",
            help="enable this param means that the pixel range of mask is 0-255",
        )
        self.parser.add_argument(
            "--positive_weight",
            type=float,
            default=1.0,
            help="(For scratch detection) decrease weight for scratch class",
        )
        self.parser.add_argument(
            "--no_update_lr",
            action="store_true",
            help="use this means we do not update the LR while training",
        )
        self.isTrain = True

    def parse(self, save=True):
        opt = BaseOptions.parse(self, save=save)
        if opt.checkpoints_dir in ("./checkpoints", "./checkpoints/"):
            opt.checkpoints_dir = str(_DEFAULT_CHECKPOINTS)
        if opt.dataroot in ("./datasets/cityscapes/", "./datasets/cityscapes"):
            opt.dataroot = str(_DEFAULT_DATAROOT)
        if opt.training_dataset in ("domain_A", "domain_B"):
            # 与 Global/test.py parameter_set + 官方 VAE 一致
            opt.no_instance = True
            opt.label_nc = 0
            opt.n_downsample_global = 3
            opt.mc = 64
            opt.k_size = 4
            opt.start_r = 1
            print(
                "Note: domain_A/domain_B preset -> "
                "no_instance=True, label_nc=0, n_downsample_global=3, "
                "mc=64, k_size=4, start_r=1"
            )
        if opt.training_dataset == "mapping":
            # 与官方 train_mapping + test.py 一致；VAE A/B 须同架构才能 load
            opt.no_instance = True
            opt.label_nc = 0
            opt.n_downsample_global = 3
            opt.mc = 64
            opt.k_size = 4
            opt.start_r = 1
            if opt.mapping_n_block == 3:
                opt.mapping_n_block = 6
            if opt.map_mc == 64:
                opt.map_mc = 512
            print(
                "Note: mapping preset -> "
                "no_instance=True, label_nc=0, n_downsample_global=3, "
                "mc=64, k_size=4, start_r=1, "
                f"mapping_n_block={opt.mapping_n_block}, map_mc={opt.map_mc}"
            )
        return opt
