# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from model.train.global_train.data.custom_dataset_data_loader import CustomDatasetDataLoader


def CreateDataLoader(opt):
    data_loader = CustomDatasetDataLoader()
    print(data_loader.name())
    data_loader.initialize(opt)
    return data_loader
