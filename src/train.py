# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "pathlib", "matplotlib", "numba"]
# ///

import numpy as np
from pathlib import Path
import model
import data
import util
from layers import *
import visual

def train_model(epochs=10, batch_size=64, learning_rate=0.001, save_path='trained_model', warmup_epochs=1, momentum=0.9, weight_decay=1e-4):
    """
    训练模型
    :param epochs: 训练轮数
    :param batch_size: 批次大小
    :param learning_rate: 初始学习率
    :param save_path: 模型保存路径
    :param warmup_epochs: warmup轮数
    :param momentum: 动量参数
    :param weight_decay: L2正则化系数
    """
    # 创建模型
    net = model.AlexNet()

    # 获取数据加载器和数据信息
    _, _, total_data_size, dataloader = data.Get_data_and_loader("fashion-mnist_train.csv", batch_size=batch_size)
    print(f"训练数据集大小: {total_data_size}")

    # 创建损失函数和优化器
    criterion = util.C_cross_entropy()

    # 估算每个epoch的批次数量，以便正确设置学习率调度
    num_batches = total_data_size // batch_size
    optimizer = util.SGD(learning_rate=learning_rate, momentum=momentum, weight_decay=weight_decay, epochs=epochs, num_batches=num_batches, warmup_epochs=warmup_epochs)

    # 记录训练指标
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    learning_rates = []

    print("开始训练...")

    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")

        # 重置数据加载器
        _, _, _, dataloader = data.Get_data_and_loader("fashion-mnist_train.csv", batch_size=batch_size)

        total_loss = 0
        correct_predictions = 0
        batch_count = 0

        for batch_x, batch_y in dataloader:
            # 确保数据形状正确
            batch_x = batch_x.reshape(-1, 28, 28, 1).astype(np.float32)

            # 前向传播
            logits = net.forward(batch_x, training=True)

            # 计算损失
            loss, probs = criterion.forward(batch_y, logits)
            total_loss += loss

            # 计算准确率
            predictions = np.argmax(probs, axis=1)
            correct_predictions += np.sum(predictions == batch_y)

            # 反向传播
            # 计算损失函数对输出的梯度
            dout = criterion.backward(batch_y, probs)

            # 模型反向传播
            net.backward(dout)

            # 更新参数
            # 获取所有需要更新的层
            layers_to_update = [
                net.conv1, net.bn1, net.fc6, net.bn6, net.fc7, net.bn7, net.output,
                net.conv2, net.bn2, net.conv3, net.bn3, net.conv4, net.bn4, net.conv5, net.bn5
            ]

            optimizer.step(layers_to_update)

            if batch_count % 100 == 0:
                print(f"Batch {batch_count}, Loss: {loss:.4f}, LR: {optimizer.learning_rate:.6f}")

            batch_count += 1

        # 每个epoch结束时打印参数统计信息
        # 打印一些层的参数统计
        print(f"  - conv1.weights: mean={net.conv1.weights.mean():.6f}, std={net.conv1.weights.std():.6f}")
        print(f"  - fc6.weights: mean={net.fc6.weights.mean():.6f}, std={net.fc6.weights.std():.6f}")
        print(f"  - output.weights: mean={net.output.weights.mean():.6f}, std={net.output.weights.std():.6f}")
        print(f"  - 当前学习率: {optimizer.learning_rate:.6f}")

        avg_loss = total_loss / batch_count
        accuracy = correct_predictions / (batch_count * batch_size)

        # 计算测试集性能
        test_loss, test_accuracy = evaluate_on_testset(net, batch_size)

        print(f"Epoch {epoch + 1} - Average Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        print(f"           - Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

        # 记录指标
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        learning_rates.append(optimizer.learning_rate)

    print("训练完成!")

    # 绘制训练过程可视化图
    visual.plot_training_curves(train_losses, train_accuracies, test_losses, test_accuracies, learning_rates, epochs, batch_size, learning_rate, warmup_epochs, momentum, weight_decay)

    # 保存训练好的模型
    save_path += f"_e{epochs}_lr{learning_rate}_bs{batch_size}_w{warmup_epochs}_m{momentum}.pkl"
    net.save_model(save_path)
    print(f"模型已保存到 {save_path}")

    return net

def evaluate_on_testset(model, batch_size=64, sample_size=500):
    """
    在测试集上评估模型（随机采样指定数量的数据）
    :param model: 训练中的模型
    :param batch_size: 批次大小
    :param sample_size: 采样测试数据的数量，默认500
    :return: 测试损失和准确率
    """
    # 获取完整测试集数据
    images, labels = data.Load_data_file("fashion-mnist_test.csv", shuffle=True)

    # 随机采样指定数量的数据
    if sample_size < len(images):
        indices = np.random.choice(len(images), size=sample_size, replace=False)
        sampled_images = images[indices]
        sampled_labels = labels[indices]
    else:
        # 如果采样数量大于等于测试集大小，就使用整个测试集
        sampled_images = images
        sampled_labels = labels

    # 对采样数据进行标准化
    set_mean = np.mean(sampled_images)
    set_std = np.std(sampled_images)
    sampled_images = (sampled_images - set_mean) / set_std

    total_loss = 0
    total_correct = 0
    total_samples = len(sampled_labels)
    criterion = util.C_cross_entropy()

    # 对采样数据进行分批处理
    num_batches = (total_samples + batch_size - 1) // batch_size  # 向上取整

    for i in range(num_batches):
        start = i * batch_size
        end = min(start + batch_size, total_samples)

        batch_x = sampled_images[start:end]
        batch_y = sampled_labels[start:end]

        # 确保数据形状正确
        batch_x = batch_x.reshape(-1, 28, 28, 1).astype(np.float32)

        # 前向传播（评估模式）
        logits = model.forward(batch_x, training=False)

        # 计算损失
        loss, probs = criterion.forward(batch_y, logits)
        total_loss += loss * len(batch_y)  # 加权平均

        # 计算准确率
        predictions = np.argmax(probs, axis=1)
        total_correct += np.sum(predictions == batch_y)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return avg_loss, accuracy

if __name__ == "__main__":
    trained_model = train_model(epochs=50, batch_size=128, learning_rate=0.008, warmup_epochs=5.6, momentum=0.9)