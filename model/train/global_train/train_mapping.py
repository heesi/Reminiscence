# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Train latent-space Mapping network (B to A translation)."""

from __future__ import annotations

import datetime
import os
import time

import numpy as np
import torch
import torchvision.utils as vutils
from torch.autograd import Variable

from model.stages.global_restore.models.mapping_model import Pix2PixHDModel_Mapping
from model.stages.global_restore.util import util
from model.train.global_train._compat import model_module
from model.train.global_train.data.data_loader import CreateDataLoader
from model.train.global_train.options.train_options import TrainOptions
from model.train.global_train.util.visualizer import Visualizer


def _decay_mapping_learning_rate(net, opt) -> None:
    """Linear LR decay after niter (train script 内实现，不依赖 model 是否已补全)."""
    lrd = opt.lr / opt.niter_decay
    lr = net.old_lr - lrd
    for param_group in net.optimizer_D.param_groups:
        param_group["lr"] = lr
    if hasattr(net, "optimizer_mapping"):
        for param_group in net.optimizer_mapping.param_groups:
            param_group["lr"] = lr
    if getattr(opt, "verbose", False):
        print("update learning rate: %f -> %f" % (net.old_lr, lr))
    net.old_lr = lr


def _save_mapping_checkpoint(net, tag, gpu_ids) -> None:
    """Save mapping weights; fallback when model.save 仍是 BaseModel 空实现."""
    from model.stages.global_restore.models.base_model import BaseModel

    if type(net).save is not BaseModel.save:
        net.save(tag)
        return
    net.save_network(net.mapping_net, "mapping_net", tag, gpu_ids)
    if net.isTrain:
        if hasattr(net, "optimizer_mapping"):
            net.save_optimizer(net.optimizer_mapping, "mapping", tag)
        net.save_optimizer(net.optimizer_D, "D", tag)


def main() -> None:
    opt = TrainOptions().parse()
    visualizer = Visualizer(opt)
    iter_path = os.path.join(opt.checkpoints_dir, opt.name, "iter.txt")
    if opt.continue_train:
        try:
            start_epoch, epoch_iter = np.loadtxt(iter_path, delimiter=",", dtype=int)
        except Exception:
            start_epoch, epoch_iter = 1, 0
        visualizer.print_save(
            "Resuming from epoch %d at iteration %d" % (start_epoch - 1, epoch_iter)
        )
    else:
        start_epoch, epoch_iter = 1, 0

    if opt.which_epoch != "latest":
        start_epoch = int(opt.which_epoch)
        visualizer.print_save(
            "Notice : Resuming from epoch %d at iteration %d"
            % (start_epoch - 1, epoch_iter)
        )

    opt.start_epoch = start_epoch

    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    dataset_size = len(dataset) * opt.batchSize
    print("#training images = %d" % dataset_size)
    if dataset_size < 100:
        print(
            "WARNING: 训练图片过少（当前 %d）。请检查 bigfile；建议至少数百张。"
            % dataset_size
        )

    model = Pix2PixHDModel_Mapping()
    model.initialize(opt)

    path = os.path.join(opt.checkpoints_dir, opt.name, "model.txt")
    net = model_module(model)
    with open(path, "w") as fd:
        if opt.use_skip_model:
            fd.write(str(net.mapping_net))
        else:
            fd.write(str(net.netG_A))
            fd.write(str(net.mapping_net))

    if opt.isTrain and len(opt.gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=opt.gpu_ids)
        net = model_module(model)

    total_steps = (start_epoch - 1) * dataset_size + epoch_iter
    display_delta = total_steps % opt.display_freq
    print_delta = total_steps % opt.print_freq

    for epoch in range(start_epoch, opt.niter + opt.niter_decay + 1):
        epoch_s_t = datetime.datetime.now()
        epoch_start_time = time.time()
        if epoch != start_epoch:
            epoch_iter = epoch_iter % dataset_size
        for i, data in enumerate(dataset, start=epoch_iter):
            iter_start_time = time.time()
            total_steps += opt.batchSize
            epoch_iter += opt.batchSize
            save_fake = total_steps % opt.display_freq == display_delta

            losses, generated = model(
                Variable(data["label"]),
                Variable(data["inst"]),
                Variable(data["image"]),
                Variable(data["feat"]),
                infer=save_fake,
            )
            losses = [torch.mean(x) if not isinstance(x, int) else x for x in losses]
            loss_dict = dict(zip(net.loss_names, losses))

            loss_D = (loss_dict["D_fake"] + loss_dict["D_real"]) * 0.5
            loss_G = (
                loss_dict["G_GAN"]
                + loss_dict.get("G_GAN_Feat", 0)
                + loss_dict.get("G_VGG", 0)
                + loss_dict.get("G_Feat_L2", 0)
                + loss_dict.get("Smooth_L1", 0)
                + loss_dict.get("G_Feat_L2_Stage_1", 0)
            )

            net.optimizer_mapping.zero_grad()
            loss_G.backward()
            net.optimizer_mapping.step()

            net.optimizer_D.zero_grad()
            loss_D.backward()
            net.optimizer_D.step()

            if i == 0 or total_steps % opt.print_freq == print_delta:
                errors = {
                    k: v.data if not isinstance(v, int) else v for k, v in loss_dict.items()
                }
                t = (time.time() - iter_start_time) / opt.batchSize
                visualizer.print_current_errors(epoch, epoch_iter, errors, t, net.old_lr)
                visualizer.plot_current_errors(errors, total_steps)

            if save_fake:
                out_dir = os.path.join(opt.outputs_dir, opt.name)
                util.mkdirs([out_dir])
                imgs_num = 5
                if opt.NL_use_mask:
                    mask = data["inst"][:imgs_num]
                    mask = mask.repeat(1, 3, 1, 1)
                    imgs = torch.cat(
                        (
                            data["label"][:imgs_num],
                            mask,
                            generated.data.cpu()[:imgs_num],
                            data["image"][:imgs_num],
                        ),
                        0,
                    )
                else:
                    imgs = torch.cat(
                        (
                            data["label"][:imgs_num],
                            generated.data.cpu()[:imgs_num],
                            data["image"][:imgs_num],
                        ),
                        0,
                    )
                imgs = (imgs + 1.0) / 2.0
                try:
                    vutils.save_image(
                        imgs,
                        out_dir + "/" + str(epoch) + "_" + str(total_steps) + ".png",
                        nrow=imgs_num,
                        padding=0,
                        normalize=True,
                    )
                except OSError as err:
                    print(err)

            if epoch_iter >= dataset_size:
                break

        epoch_e_t = datetime.datetime.now()
        print(
            "End of epoch %d / %d \t Time Taken: %s"
            % (epoch, opt.niter + opt.niter_decay, str(epoch_e_t - epoch_s_t))
        )

        if epoch % opt.save_epoch_freq == 0:
            print(
                "saving the model at the end of epoch %d, iters %d"
                % (epoch, total_steps)
            )
            _save_mapping_checkpoint(net, "latest", opt.gpu_ids)
            _save_mapping_checkpoint(net, epoch, opt.gpu_ids)
            np.savetxt(iter_path, (epoch + 1, 0), delimiter=",", fmt="%d")

        if (opt.niter_fix_global != 0) and (epoch == opt.niter_fix_global):
            net.update_fixed_params()

        if epoch > opt.niter:
            _decay_mapping_learning_rate(net, opt)

    ckpt_dir = os.path.join(opt.checkpoints_dir, opt.name)
    preview_dir = os.path.join(opt.outputs_dir, opt.name)
    print(
        "\nTraining finished.\n"
        "  Checkpoints: %s\n"
        "    e.g. latest_net_mapping_net.pth\n"
        "  Preview images: %s\n"
        "  Loss log: %s"
        % (ckpt_dir, preview_dir, os.path.join(ckpt_dir, "loss_log.txt"))
    )


if __name__ == "__main__":
    main()
