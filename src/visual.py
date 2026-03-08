# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "pathlib", "matplotlib", "numba"]
# ///

import matplotlib.pyplot as plt
import numpy as np

def plot_conv1_filters(model, model_path=None):
    """
    可视化第一个卷积层的滤波器
    :param model: 训练好的模型
    :param model_path: 模型文件路径，用于生成保存的图像文件名
    """
    # 获取conv1层的权重
    conv1_weights = model.conv1.weights  # 形状为 (out_channels, in_channels, kernel_size, kernel_size)

    # 获取滤波器数量
    num_filters = conv1_weights.shape[0]

    # 计算网格大小
    grid_size = int(np.ceil(np.sqrt(num_filters)))

    # 创建图像
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))
    fig.suptitle('Conv1 Layer Filters Visualization', fontsize=16)

    # 遍历每个滤波器
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size

        if i < num_filters:
            # 选择第一个输入通道的滤波器（因为Fashion MNIST是灰度图，只有一个通道）
            filter_weights = conv1_weights[i, 0, :, :]

            # 归一化权重值到0-1区间以便显示
            filter_min, filter_max = filter_weights.min(), filter_weights.max()
            if filter_max != filter_min:
                filter_weights = (filter_weights - filter_min) / (filter_max - filter_min)
            else:
                filter_weights = np.zeros_like(filter_weights)

            # 在子图中显示滤波器
            axes[row, col].imshow(filter_weights, cmap='viridis')
            axes[row, col].set_title(f'Filter {i+1}', fontsize=10)
            axes[row, col].axis('off')
        else:
            # 如果网格大于滤波器数量，则隐藏多余的子图
            axes[row, col].axis('off')

    plt.tight_layout()

    # 生成保存的图像文件名
    if model_path:
        # 提取模型文件名（不包含路径和扩展名）
        import os
        base_name = os.path.splitext(os.path.basename(model_path))[0]
        save_path = f"conv1_filters_{base_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Conv1滤波器可视化已保存为 {save_path}")
    else:
        plt.savefig("conv1_filters.png", dpi=150, bbox_inches='tight')
        print("Conv1滤波器可视化已保存为 conv1_filters.png")

    plt.show()

def visualize_conv1_features(model, input_image, model_path=None):
    """
    可视化第一卷积层的输出特征图
    同时显示原始图像和32个通道的特征图
    :param model: 训练好的模型
    :param input_image: 输入图像 (28, 28, 1)
    :param model_path: 模型文件路径，用于生成保存的图像文件名
    """
    # 前向传播获取conv1的输出
    conv1_output = model.conv1.forward(input_image)

    # 获取conv1输出的通道数
    num_channels = conv1_output.shape[1]  # conv1_output shape: (batch_size, channels, height, width)

    # 准备图像：6x6网格，左上角4个位置放原图，其余位置放特征图
    fig, axes = plt.subplots(6, 6, figsize=(15, 15))
    fig.suptitle('Original Image and Conv1 Feature Maps Visualization', fontsize=16)

    # 显示原始图像 (在左上角4个位置)
    original_img = input_image.reshape(28, 28)
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=10)
    axes[0, 0].axis('off')

    # 在其他几个位置也重复展示原图作为对比
    for i, (row, col) in enumerate([(0, 1), (1, 0), (1, 1)]):
        axes[row, col].imshow(original_img, cmap='gray')
        axes[row, col].set_title(f'Original Image', fontsize=10)
        axes[row, col].axis('off')

    # 显示特征图 - 限制显示的数量不超过可用的通道数和剩余网格数
    num_feature_maps = min(num_channels, 32)  # 只显示前32个通道或可用通道数（取较小值）
    for i in range(num_feature_maps):
        # 计算在网格中的位置，跳过左上角的4个位置
        grid_pos = i + 4  # 加4是因为前4个位置被原图占用了
        row = grid_pos // 6
        col = grid_pos % 6

        if row < 6 and col < 6:  # 确保在网格范围内
            # 获取第i个通道的特征图
            feature_map = conv1_output[0, i, :, :]  # 第0个样本的第i个通道

            # 归一化特征图用于显示
            feature_min, feature_max = feature_map.min(), feature_map.max()
            if feature_max != feature_min:
                feature_map = (feature_map - feature_min) / (feature_max - feature_min)
            else:
                feature_map = np.zeros_like(feature_map)

            axes[row, col].imshow(feature_map, cmap='viridis')
            axes[row, col].set_title(f'Channel {i+1}', fontsize=8)
            axes[row, col].axis('off')

    # 隐藏多余的子图
    for row in range(6):
        for col in range(6):
            pos = row * 6 + col
            if pos < 4:  # 跳过已用于显示原图的4个位置
                continue
            elif pos < 4 + num_feature_maps:  # 跳过已用于显示特征图的位置
                continue
            else:  # 隐藏未使用的子图
                axes[row, col].axis('off')

    plt.tight_layout()

    # 生成保存的图像文件名
    if model_path:
        # 提取模型文件名（不包含路径和扩展名）
        import os
        base_name = os.path.splitext(os.path.basename(model_path))[0]
        save_path = f"conv1_features_{base_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Conv1特征图可视化已保存为 {save_path}")
    else:
        plt.savefig("conv1_features.png", dpi=150, bbox_inches='tight')
        print("Conv1特征图可视化已保存为 conv1_features.png")

    plt.show()

def plot_training_curves(train_losses, train_accuracies, test_losses, test_accuracies, learning_rates, epochs, batch_size, learning_rate, warmup_epochs, momentum, weight_decay):
    """
    绘制训练过程可视化图
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    epochs_range = range(1, epochs + 1)

    # 绘制损失曲线
    axes[0, 0].plot(epochs_range, train_losses, label='Train Loss', marker='o')
    axes[0, 0].plot(epochs_range, test_losses, label='Test Loss', marker='s')
    axes[0, 0].set_title(f'Training and Test Loss\nLR:{learning_rate}, BS:{batch_size}, WU:{warmup_epochs}, M:{momentum}, WD:{weight_decay}')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # 绘制准确率曲线 - 添加学习率曲线（柔和颜色）
    axes[0, 1].plot(epochs_range, train_accuracies, label='Train Accuracy', marker='o')
    axes[0, 1].plot(epochs_range, test_accuracies, label='Test Accuracy', marker='s')

    # 为准确率图添加一个第二y轴，显示学习率（柔和颜色）
    ax_twin = axes[0, 1].twinx()
    ax_twin.plot(epochs_range, learning_rates, label='Learning Rate', color='lightgray', linestyle='--', alpha=0.6)
    ax_twin.set_ylabel('Learning Rate', color='lightgray')
    ax_twin.tick_params(axis='y', labelcolor='lightgray')

    # 合并图例
    lines1, labels1 = axes[0, 1].get_legend_handles_labels()
    lines2, labels2 = ax_twin.get_legend_handles_labels()
    axes[0, 1].legend(lines1 + lines2, labels1 + labels2, loc='best')

    axes[0, 1].set_title(f'Training and Test Accuracy\nLR:{learning_rate}, BS:{batch_size}, WU:{warmup_epochs}, M:{momentum}, WD:{weight_decay}')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].grid(True)

    # 绘制损失和准确率组合图
    ax1 = axes[1, 0]
    ax2 = ax1.twinx()

    line1 = ax1.plot(epochs_range, train_losses, label='Train Loss', color='blue', marker='o')
    line2 = ax2.plot(epochs_range, train_accuracies, label='Train Accuracy', color='orange', marker='s')

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='blue')
    ax2.set_ylabel('Accuracy', color='orange')

    # 为这个图也添加一个学习率曲线（柔和颜色）
    ax3 = ax1.twinx()  # 创建第三个y轴用于学习率
    # 调整轴的位置，避免重叠
    ax3.spines["right"].set_position(("outward", 60))
    line3 = ax3.plot(epochs_range, learning_rates, label='Learning Rate', color='lightgray', linestyle='--', alpha=0.6)
    ax3.set_ylabel('Learning Rate', color='lightgray')
    ax3.tick_params(axis='y', labelcolor='lightgray')

    # 合并图例
    lines = line1 + line2 + line3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='best')

    ax1.set_title(f'Train Loss & Accuracy\nLR:{learning_rate}, BS:{batch_size}, WU:{warmup_epochs}, M:{momentum}, WD:{weight_decay}')
    ax1.grid(True)

    # 绘制最终的综合图 - 专注于准确率，以柔和颜色显示学习率
    axes[1, 1].plot(epochs_range, train_accuracies, label='Train Accuracy', marker='o', color='blue')
    axes[1, 1].plot(epochs_range, test_accuracies, label='Test Accuracy', marker='s', color='red')

    # 添加学习率曲线（柔和颜色）
    ax_lr = axes[1, 1].twinx()
    ax_lr.plot(epochs_range, learning_rates, label='Learning Rate', color='lightblue', linestyle='--', alpha=0.4, linewidth=1)
    ax_lr.set_ylabel('Learning Rate', color='lightblue', fontsize=10)
    ax_lr.tick_params(axis='y', labelcolor='lightblue', labelsize=8)

    # 合并图例
    lines1, labels1 = axes[1, 1].get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    axes[1, 1].legend(lines1 + lines2, labels1 + labels2, loc='lower right')

    axes[1, 1].set_title(f'Accuracy with Learning Rate\nLR:{learning_rate}, BS:{batch_size}, WU:{warmup_epochs}, M:{momentum}, WD:{weight_decay}')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].grid(True)

    plt.tight_layout()

    # 保存图像，文件名包含所有参数信息
    save_name = f"train_curve_e{epochs}_lr{learning_rate}_bs{batch_size}_w{warmup_epochs}_m{momentum}_wd{weight_decay}.png"
    plt.savefig(save_name, dpi=150, bbox_inches='tight')
    print(f"训练曲线图已保存为 {save_name}")