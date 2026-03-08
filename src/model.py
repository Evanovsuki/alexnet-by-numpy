# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "numpy", "pathlib", "matplotlib"]
# ///

import layers
import data
import util
import numpy as np

class AlexNet():
    def __init__(self, input_shape=(28, 28, 1), num_classes=10):
        self.l2_lambda = 0.001

        # 第一个卷积块
        self.conv1 = layers.Conv2D(in_channels=input_shape[2], out_channels=32, kernel_size=5, stride=1, padding=2)
        self.bn1 = layers.BatchNormalization(in_dim=32)
        self.relu1 = layers.ReLU()
        self.pool1 = layers.MaxPooling2D(kernel_size=2, stride=2)
        # 输出：32*14*14

        # 第二个卷积块
        self.conv2 = layers.Conv2D(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn2 = layers.BatchNormalization(in_dim=64)
        self.relu2 = layers.ReLU()
        self.pool2 = layers.MaxPooling2D(kernel_size=2, stride=2)
        # 输出：64*7*7

        # 第三个卷积块
        self.conv3 = layers.Conv2D(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = layers.BatchNormalization(in_dim=128)
        self.relu3 = layers.ReLU()
        # 输出：128*7*7

        # 第四个卷积块
        self.conv4 = layers.Conv2D(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.bn4 = layers.BatchNormalization(in_dim=128)
        self.relu4 = layers.ReLU()
        # 输出：128*7*7

        # 第五个卷积块
        self.conv5 = layers.Conv2D(in_channels=128, out_channels=64, kernel_size=3, stride=2, padding=1)
        self.bn5 = layers.BatchNormalization(in_dim=64)
        self.relu5 = layers.ReLU()
        self.pool5 = layers.MaxPooling2D(kernel_size=2, stride=2)
        # 输出：64*2*2

        # 展平
        self.flatten = layers.Flatten(input_shape=(64, 2, 2))

        # 全连接层
        self.fc6 = layers.Linear(in_dim=64*2*2, out_dim=512)
        self.bn6 = layers.BatchNormalization(in_dim=512)
        self.relu6 = layers.ReLU()
        self.drop6 = layers.Dropout(0.5)

        self.fc7 = layers.Linear(in_dim=512, out_dim=256)
        self.bn7 = layers.BatchNormalization(in_dim=256)
        self.relu7 = layers.ReLU()
        self.drop7 = layers.Dropout(0.5)

        self.output = layers.Linear(in_dim=256, out_dim=num_classes)
        self.softmax = layers.Softmax()

    def forward(self, X, training=True):
        X = self.conv1(X)
        X = self.bn1(X, training=training)
        X = self.relu1(X)
        X = self.pool1(X)

        X = self.conv2(X)
        X = self.bn2(X, training=training)
        X = self.relu2(X)
        X = self.pool2(X)

        X = self.conv3(X)
        X = self.bn3(X, training=training)
        X = self.relu3(X)

        X = self.conv4(X)
        X = self.bn4(X, training=training)
        X = self.relu4(X)

        X = self.conv5(X)
        X = self.bn5(X, training=training)
        X = self.relu5(X)
        X = self.pool5(X)

        X = self.flatten(X)

        X = self.fc6(X)
        X = self.bn6(X, training=training)
        X = self.relu6(X)
        X = self.drop6(X, training=training)

        X = self.fc7(X)
        X = self.bn7(X, training=training)
        X = self.relu7(X)
        X = self.drop7(X, training=training)

        X = self.output(X)

        return X

    def backward(self, dout):
        """
        模型的反向传播
        :param dout: 从损失函数传来的梯度
        :return: 传给前一层的梯度（对于输入层无实际意义）
        """
        # 反向传播通过所有的层
        dout = self.output.backward(dout)

        dout = self.drop7.backward(dout)
        dout = self.relu7.backward(dout)
        dout = self.bn7.backward(dout)
        dout = self.fc7.backward(dout)

        dout = self.drop6.backward(dout)
        dout = self.relu6.backward(dout)
        dout = self.bn6.backward(dout)
        dout = self.fc6.backward(dout)

        dout = self.flatten.backward(dout)

        dout = self.pool5.backward(dout)
        dout = self.relu5.backward(dout)
        dout = self.bn5.backward(dout)
        dout = self.conv5.backward(dout)

        dout = self.relu4.backward(dout)
        dout = self.bn4.backward(dout)
        dout = self.conv4.backward(dout)

        dout = self.relu3.backward(dout)
        dout = self.bn3.backward(dout)
        dout = self.conv3.backward(dout)

        dout = self.pool2.backward(dout)
        dout = self.relu2.backward(dout)
        dout = self.bn2.backward(dout)
        dout = self.conv2.backward(dout)

        dout = self.pool1.backward(dout)
        dout = self.relu1.backward(dout)
        dout = self.bn1.backward(dout)
        dout = self.conv1.backward(dout)

        return dout

    def predict(self, X):
        logits = self.forward(X, training=False)
        probs = self.softmax(logits)
        return probs

    def save_model(self, filepath):
        """
        保存模型参数
        :param filepath: 保存路径
        """
        import pickle

        # 收集所有层的参数
        model_state = {
            'conv1': {'weights': self.conv1.weights, 'bias': self.conv1.bias},
            'bn1': {'gamma': self.bn1.gamma, 'beta': self.bn1.beta, 'running_mean': self.bn1.running_mean, 'running_var': self.bn1.running_var},
            'conv2': {'weights': self.conv2.weights, 'bias': self.conv2.bias},
            'bn2': {'gamma': self.bn2.gamma, 'beta': self.bn2.beta, 'running_mean': self.bn2.running_mean, 'running_var': self.bn2.running_var},
            'conv3': {'weights': self.conv3.weights, 'bias': self.conv3.bias},
            'bn3': {'gamma': self.bn3.gamma, 'beta': self.bn3.beta, 'running_mean': self.bn3.running_mean, 'running_var': self.bn3.running_var},
            'conv4': {'weights': self.conv4.weights, 'bias': self.conv4.bias},
            'bn4': {'gamma': self.bn4.gamma, 'beta': self.bn4.beta, 'running_mean': self.bn4.running_mean, 'running_var': self.bn4.running_var},
            'conv5': {'weights': self.conv5.weights, 'bias': self.conv5.bias},
            'bn5': {'gamma': self.bn5.gamma, 'beta': self.bn5.beta, 'running_mean': self.bn5.running_mean, 'running_var': self.bn5.running_var},
            'fc6': {'weights': self.fc6.weights, 'biases': self.fc6.biases},
            'bn6': {'gamma': self.bn6.gamma, 'beta': self.bn6.beta, 'running_mean': self.bn6.running_mean, 'running_var': self.bn6.running_var},
            'fc7': {'weights': self.fc7.weights, 'biases': self.fc7.biases},
            'bn7': {'gamma': self.bn7.gamma, 'beta': self.bn7.beta, 'running_mean': self.bn7.running_mean, 'running_var': self.bn7.running_var},
            'output': {'weights': self.output.weights, 'biases': self.output.biases}
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_state, f)

        print(f"模型已保存至 {filepath}")

    def load_model(self, filepath):
        """
        加载模型参数
        :param filepath: 加载路径
        """
        import pickle

        with open(filepath, 'rb') as f:
            model_state = pickle.load(f)

        # 恢复所有层的参数
        self.conv1.weights = model_state['conv1']['weights']
        self.conv1.bias = model_state['conv1']['bias']
        self.bn1.gamma = model_state['bn1']['gamma']
        self.bn1.beta = model_state['bn1']['beta']
        self.bn1.running_mean = model_state['bn1']['running_mean']
        self.bn1.running_var = model_state['bn1']['running_var']
        self.conv2.weights = model_state['conv2']['weights']
        self.conv2.bias = model_state['conv2']['bias']
        self.bn2.gamma = model_state['bn2']['gamma']
        self.bn2.beta = model_state['bn2']['beta']
        self.bn2.running_mean = model_state['bn2']['running_mean']
        self.bn2.running_var = model_state['bn2']['running_var']
        self.conv3.weights = model_state['conv3']['weights']
        self.conv3.bias = model_state['conv3']['bias']
        self.bn3.gamma = model_state['bn3']['gamma']
        self.bn3.beta = model_state['bn3']['beta']
        self.bn3.running_mean = model_state['bn3']['running_mean']
        self.bn3.running_var = model_state['bn3']['running_var']
        self.conv4.weights = model_state['conv4']['weights']
        self.conv4.bias = model_state['conv4']['bias']
        self.bn4.gamma = model_state['bn4']['gamma']
        self.bn4.beta = model_state['bn4']['beta']
        self.bn4.running_mean = model_state['bn4']['running_mean']
        self.bn4.running_var = model_state['bn4']['running_var']
        self.conv5.weights = model_state['conv5']['weights']
        self.conv5.bias = model_state['conv5']['bias']
        self.bn5.gamma = model_state['bn5']['gamma']
        self.bn5.beta = model_state['bn5']['beta']
        self.bn5.running_mean = model_state['bn5']['running_mean']
        self.bn5.running_var = model_state['bn5']['running_var']
        self.fc6.weights = model_state['fc6']['weights']
        self.fc6.biases = model_state['fc6']['biases']
        self.bn6.gamma = model_state['bn6']['gamma']
        self.bn6.beta = model_state['bn6']['beta']
        self.bn6.running_mean = model_state['bn6']['running_mean']
        self.bn6.running_var = model_state['bn6']['running_var']
        self.fc7.weights = model_state['fc7']['weights']
        self.fc7.biases = model_state['fc7']['biases']
        self.bn7.gamma = model_state['bn7']['gamma']
        self.bn7.beta = model_state['bn7']['beta']
        self.bn7.running_mean = model_state['bn7']['running_mean']
        self.bn7.running_var = model_state['bn7']['running_var']
        self.output.weights = model_state['output']['weights']
        self.output.biases = model_state['output']['biases']

        print(f"模型已从 {filepath} 加载")

def main():
    # 测试真正的批量预测
    print("开始测试批量预测...")

    # 生成一个包含5个图像的批次
    batch_images = np.zeros((5, 28, 28, 1))  # 批次形状为 (5, 28, 28, 1)
    labels = []

    for i in range(5):
        image, label = data.Sample_image("fashion-mnist_train.csv")
        batch_images[i] = image.reshape(28, 28, 1)  # 确保图像形状为 (28, 28, 1)
        labels.append(label)

    model = AlexNet()
    # 使用批量预测方法
    batch_predictions = model.predict(batch_images, training=False)
    predicted_classes = np.argmax(batch_predictions, axis=1)

    # 显示结果
    plt.figure(figsize=(15, 3))
    for i in range(5):
        print(f"图像 {i+1} - 预测结果: {predicted_classes[i]}, 真实标签: {labels[i]}")

        # 显示图像
        plt.subplot(1, 5, i+1)
        plt.imshow(batch_images[i].reshape(28, 28), cmap='gray')
        plt.title(f'Pred: {predicted_classes[i]}')
        plt.axis('off')

    plt.show()

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    main()
