# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""Train Domain A VAE (clean image domain encoder/decoder)."""

from __future__ import annotations

import os
import time

import numpy as np
import torch
import torchvision.utils as vutils
from torch.autograd import Variable

from model.stages.global_restore.models.models import create_da_model
from model.stages.global_restore.util import util
from model.train.global_train._compat import model_module
from model.train.global_train.data.data_loader import CreateDataLoader
from model.train.global_train.options.train_options import TrainOptions
from model.train.global_train.util.visualizer import Visualizer


def main() -> None:
    opt = TrainOptions().parse()

    if opt.debug:
        opt.display_freq = 1
        opt.print_freq = 1
        opt.niter = 1
        opt.niter_decay = 0
        opt.max_dataset_size = 10

    data_loader = CreateDataLoader(opt)
    dataset = data_loader.load_data()
    dataset_size = len(dataset) * opt.batchSize
    print("#training images = %d" % dataset_size)
    if dataset_size < 100:
        print(
            "WARNING: 训练图片过少（当前 %d）。请检查 bigfile 是否只打包了 1 张图；"
            "建议至少数百张。见 model/datasets/global/README.md"
            % dataset_size
        )

    path = os.path.join(opt.checkpoints_dir, opt.name, "model.txt")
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

    model = create_da_model(opt)
    net = model_module(model)
    with open(path, "w") as fd:
        fd.write(str(net.netG))
        fd.write(str(net.netD))

    total_steps = (start_epoch - 1) * dataset_size + epoch_iter
    display_delta = total_steps % opt.display_freq
    print_delta = total_steps % opt.print_freq

    for epoch in range(start_epoch, opt.niter + opt.niter_decay + 1):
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
            loss_featD = (loss_dict["featD_fake"] + loss_dict["featD_real"]) * 0.5
            loss_G = (
                loss_dict["G_GAN"]
                + loss_dict.get("G_GAN_Feat", 0)
                + loss_dict.get("G_VGG", 0)
                + loss_dict["G_KL"]
                + loss_dict["G_featD"]
            )

            net.optimizer_G.zero_grad()
            loss_G.backward()
            net.optimizer_G.step()

            net.optimizer_D.zero_grad()
            loss_D.backward()
            net.optimizer_D.step()

            net.optimizer_featD.zero_grad()
            loss_featD.backward()
            net.optimizer_featD.step()

            if total_steps % opt.print_freq == print_delta:
                errors = {
                    k: v.data if not isinstance(v, int) else v for k, v in loss_dict.items()
                }
                t = (time.time() - iter_start_time) / opt.batchSize
                visualizer.print_current_errors(epoch, epoch_iter, errors, t, net.old_lr)
                visualizer.plot_current_errors(errors, total_steps)

            if save_fake:
                out_dir = os.path.join(opt.outputs_dir, opt.name)
                util.mkdirs([out_dir])
                imgs_num = data["label"].shape[0]
                imgs = torch.cat(
                    (data["label"], generated.data.cpu(), data["image"]), 0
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

        print(
            "End of epoch %d / %d \t Time Taken: %d sec"
            % (epoch, opt.niter + opt.niter_decay, time.time() - epoch_start_time)
        )

        if epoch % opt.save_epoch_freq == 0:
            print(
                "saving the model at the end of epoch %d, iters %d"
                % (epoch, total_steps)
            )
            net.save("latest")
            net.save(epoch)
            np.savetxt(iter_path, (epoch + 1, 0), delimiter=",", fmt="%d")

        if (opt.niter_fix_global != 0) and (epoch == opt.niter_fix_global):
            net.update_fixed_params()

        if epoch > opt.niter:
            net.update_learning_rate()

    ckpt_dir = os.path.join(opt.checkpoints_dir, opt.name)
    preview_dir = os.path.join(opt.outputs_dir, opt.name)
    print(
        "\nTraining finished.\n"
        "  Checkpoints (.pth): %s\n"
        "    e.g. latest_net_G.pth, latest_net_D.pth, latest_net_featD.pth\n"
        "  Preview images (.png): %s\n"
        "    e.g. 100_100.png = epoch 100, step 100 (not a weight file)\n"
        "  Loss log: %s"
        % (ckpt_dir, preview_dir, os.path.join(ckpt_dir, "loss_log.txt"))
    )


if __name__ == "__main__":
    main()
