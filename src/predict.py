# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "numba", "pathlib", "matplotlib", "scikit-learn", "seaborn"]
# ///

import numpy as np
import model
import data
import util
import visual
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

def predict(model, test_images):
    """
    对测试图像进行预测
    :param model: 训练好的模型
    :param test_images: 测试图像 (batch_size, 28, 28, 1)
    :return: 预测结果 (batch_size, num_classes)
    """
    # 设置模型为评估模式
    logits = model.forward(test_images, training=False)

    # 手动应用softmax而不依赖Softmax层
    exp_scores = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    return probs

def full_evaluation(model, batch_size=64, model_path=None, num_visual_samples=10):
    """
    完整的模型评估：准确率、分类报告、混淆矩阵、可视化预测
    :param model: 训练好的模型
    :param batch_size: 批次大小
    :param model_path: 模型文件路径，用于生成保存的图像文件名
    :param num_visual_samples: 可视化样本数量
    """
    print("开始完整模型评估，使用完整的测试集...")

    # 获取测试集数据加载器
    _, _, _, test_dataloader = data.Get_data_and_loader("fashion-mnist_test.csv", batch_size=batch_size)

    all_predictions = []
    all_true_labels = []
    all_images = []  # 保存图像用于可视化
    correct = 0
    total = 0
    batch_count = 0  # 添加批次计数

    for batch_x, batch_y in test_dataloader:
        # 确保数据形状正确
        batch_x = batch_x.reshape(-1, 28, 28, 1).astype(np.float32)

        # 预测
        logits = predict(model, batch_x)
        predicted_labels = np.argmax(logits, axis=1)

        # 计算正确预测的数量
        correct += np.sum(predicted_labels == batch_y)
        total += len(batch_y)
        batch_count += 1

        # 保存预测和真实标签，用于后续的详细评估
        all_predictions.append(predicted_labels)
        all_true_labels.append(batch_y)
        all_images.append(batch_x)  # 保存图像用于可视化

        # 每处理15个批次打印一次日志
        if batch_count % 15 == 0:  # 每15个批次打印一次
            print(f"已评估 {total} 个样本（批次 {batch_count}），当前准确率: {correct/total:.4f}")

    # 合并所有批次的预测和标签
    all_predictions = np.hstack(all_predictions)
    all_true_labels = np.hstack(all_true_labels)
    all_images = np.vstack(all_images)

    # 计算总体准确率
    accuracy = correct / total
    print(f"最终准确率: {accuracy:.4f}")

    # 打印分类报告
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    print("\n详细分类报告:")
    print(classification_report(all_true_labels, all_predictions, target_names=class_names))

    # 绘制混淆矩阵
    plot_confusion_matrix_from_data(all_predictions, all_true_labels, model_path)

    # 可视化预测结果
    visualize_predictions_from_data(model, all_images, all_true_labels, num_visual_samples)

def visualize_predictions_from_data(model, all_images, all_true_labels, num_samples=10):
    """
    使用预加载的数据可视化模型的预测结果
    :param model: 训练好的模型
    :param all_images: 所有测试图像
    :param all_true_labels: 所有真实标签
    :param num_samples: 要可视化的样本数
    """
    # 选择要可视化的样本
    indices = np.random.choice(len(all_images), size=num_samples, replace=False)
    sample_images = all_images[indices]
    sample_labels = all_true_labels[indices]

    # 进行预测
    logits = predict(model, sample_images)
    predictions = np.argmax(logits, axis=1)

    # 计算置信度
    confidences = np.max(logits, axis=1)

    # 可视化
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.ravel()

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    for i in range(num_samples):
        axes[i].imshow(sample_images[i].reshape(28, 28), cmap='gray')
        axes[i].set_title(f'True: {class_names[sample_labels[i]]}\nPred: {class_names[predictions[i]]}\nConf: {confidences[i]:.2f}')
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_from_data(all_predictions, all_true_labels, model_path=None):
    """
    使用预测结果和真实标签绘制混淆矩阵
    :param all_predictions: 所有预测结果
    :param all_true_labels: 所有真实标签
    :param model_path: 模型文件路径，用于生成保存的图像文件名
    """
    print("正在生成混淆矩阵，请稍等...")

    # 计算混淆矩阵
    cm = confusion_matrix(all_true_labels, all_predictions)

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 生成保存的图像文件名
    if model_path:
        # 替换路径中的trained_model为confusion_matrix
        base_name = model_path.replace("trained_model", "confusion_matrix")
        # 添加.png扩展名
        save_path = f"{base_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵已保存为 {save_path}")
    else:
        # 如果没有提供模型路径，使用默认名称
        plt.savefig("confusion_matrix.png", dpi=150, bbox_inches='tight')
        print("混淆矩阵已保存为 confusion_matrix.png")

    plt.show()

def main():
    # 创建新模型
    print("创建新模型...")
    net = model.AlexNet()
    model_version = input("要使用的模型类别：")

    # 尝试加载训练好的模型权重
    try:
        net.load_model(f'{model_version}')
        print(f"已从 '{model_version}' 加载训练好的权重")
    except FileNotFoundError:
        print("未找到已训练的模型文件 '{model_version}'，使用随机初始化的权重")
        return  # 如果没找到模型文件，直接返回

    # 可视化Conv1层滤波器
    print("\n开始可视化Conv1层滤波器...")
    visual.plot_conv1_filters(net, model_path=model_version)

    # 可视化Conv1层输出的特征图
    print("\n开始可视化Conv1层输出特征图...")
    test_image, true_label = data.Sample_image("fashion-mnist_test.csv")
    test_input = test_image.reshape(1, 28, 28, 1).astype(np.float32)  # 添加批次维度
    visual.visualize_conv1_features(net, test_input, model_path=model_version)

    # 测试单个预测
    print("测试单个预测...")
    test_image, true_label = data.Sample_image("fashion-mnist_test.csv")
    test_image = test_image.reshape(1, 28, 28, 1).astype(np.float32)

    probs = predict(net, test_image)
    predicted_label = np.argmax(probs)

    class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    print(f"真实标签: {class_names[true_label]}, 预测标签: {class_names[predicted_label]}, 预测概率: {probs[0][predicted_label]:.4f}")

    # 执行完整的模型评估（一次遍历完成准确率、分类报告、混淆矩阵和可视化）
    print("\n开始完整模型评估...")
    full_evaluation(net, model_path=model_version, num_visual_samples=10)

if __name__ == "__main__":
    main()