# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "matplotlib"]
# ///

import pandas as pd
import numpy as np
import pathlib

DATA_DIR = pathlib.Path(r"./Fashion_MNIST")

def Load_data_file(filename: str, shuffle:bool=True):
    '''读取数据文件，返回图像和标签'''
    try:
        train_data = pd.read_csv(DATA_DIR / filename)
        labels = train_data["label"]
        labels = np.array(labels, dtype = np.uint8)
        images = train_data.drop(columns=["label"]).values.reshape(-1, 28, 28)
        images = np.array(images, dtype = np.uint8)
        if shuffle:
            indices = np.random.permutation(len(images))
            images = images[indices]
            labels = labels[indices]
        return images, labels
    except FileNotFoundError:
        raise FileNotFoundError(f"File {filename} not found in {DATA_DIR}")

def Get_data_and_loader(filename:str, batch_size:int = 64, shuffle:bool=True):
    '''返回数据集均值、标准差、样本数量以及Dataloader'''
    images, labels = Load_data_file(filename)
    num_samples = len(images)
    if num_samples != len(labels):
        raise ValueError("Number of images does not match number of labels")
    if batch_size > num_samples:
        raise ValueError("Batch size cannot be greater than number of samples")

    set_mean = np.mean(images)
    set_std = np.std(images)
    images = (images - set_mean) / set_std

    def Dataloader():
        num_batches = num_samples // batch_size
        for i in range(num_batches):
            start = i * batch_size
            end = min(start + batch_size, num_samples)
            yield images[start:end], labels[start:end]
    return set_mean, set_std, num_samples, Dataloader()

def Sample_image(filename:str, index:int|None=None):
    images, labels = Load_data_file(filename)
    if index is None:
        index = np.random.randint(0, len(images))
    return images[index], labels[index]

def Batch_norm(input_batch:np.ndarray, running_mean:np.ndarray, running_var:np.ndarray, momentum:float=0.95, eps:float=1e-5, training:bool=False):
    '''
    对输入批次进行批标准化
    输入参数：
        input_batch: 待处理的数据，可能是训练数据、层间数据或者测试数据
        running_mean: 层间均值，训练时会更新
        running_var: 层间的方差，训练时会更新
        momentum: 训练时的动量因子
        eps: 防止除零的小常数(无所谓)
        training: 是否为训练模式
    返回值：
        normalized_batch: 标准化后的数据
        updated_running_mean: 更新后的均值
        updated_running_var: 更新后的方差

    '''
    if training:
        batch_mean = np.mean(input_batch, axis=0)
        batch_var = np.var(input_batch, axis=0)

        normalized_batch = (input_batch - batch_mean) / np.sqrt(batch_var + eps)

        updated_running_mean = momentum * running_mean + (1 - momentum) * batch_mean
        updated_running_var = momentum * running_var + (1 - momentum) * batch_var
    else:
        normalized_batch = (input_batch - running_mean) / np.sqrt(running_var + eps)
        updated_running_mean = None
        updated_running_var = None

    return normalized_batch, updated_running_mean, updated_running_var

def main():
    for name in ["train", "test"]:
        images, labels = Load_data_file(f"fashion-mnist_{name}.csv")
        print(images.shape, labels.shape)
        idx = np.random.randint(0, len(images))
        print(f"Sample index: {idx}, Label: {labels[idx]}")
        plt.imshow(images[idx].reshape(28, 28), cmap='gray')
        plt.show()

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    main()