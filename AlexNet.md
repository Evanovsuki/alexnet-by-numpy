输入: X ∈ ℝ^(N × 1 × 28 × 28)   // N 为 batch size
输出: logits ∈ ℝ^(N × 10)

// 第1卷积块
conv1 = Conv2D(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2)
bn1 = BatchNorm2D(num_features=32)
relu1 = ReLU(bn1(conv1(X)))
pool1 = MaxPool2D(kernel_size=2, stride=2)(relu1)    // 输出: 32 × 14 × 14

// 第2卷积块
conv2 = Conv2D(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
bn2 = BatchNorm2D(num_features=64)
relu2 = ReLU(bn2(conv2(pool1)))
pool2 = MaxPool2D(kernel_size=2, stride=2)(relu2)    // 输出: 64 × 7 × 7

// 第3卷积层
conv3 = Conv2D(in_channels=64, out_channels=128, kernel_size=3, padding=1)
bn3 = BatchNorm2D(num_features=128)
relu3 = ReLU(bn3(conv3(pool2)))

// 第4卷积层
conv4 = Conv2D(in_channels=128, out_channels=128, kernel_size=3, padding=1)
bn4 = BatchNorm2D(num_features=128)
relu4 = ReLU(bn4(conv4(relu3)))

// 第5卷积层
conv5 = Conv2D(in_channels=128, out_channels=64, kernel_size=3, padding=1)
bn5 = BatchNorm2D(num_features=64)
relu5 = ReLU(bn5(conv5(relu4)))
pool5 = MaxPool2D(kernel_size=2, stride=2)(relu5)    // 输出: 64 × 3 × 3

// 展平
flat = Flatten(pool5)                             // → (N × 576)

// 全连接层 + Dropout + BatchNorm
fc6 = Dense(in_features=576, out_features=512)
bn6 = BatchNorm1D(num_features=512)
relu6 = ReLU(bn6(fc6(flat)))
drop6 = Dropout(p=0.5)(relu6)

fc7 = Dense(in_features=512, out_features=256)
bn7 = BatchNorm1D(num_features=256)
relu7 = ReLU(bn7(fc7(drop6)))
drop7 = Dropout(p=0.5)(relu7)

// 输出层（10 类）
pre_output = Dense(in_features=256, out_features=10)(drop7)

// L2正则化系数
l2_lambda = 0.001

返回 softmax(pre_output-max(pre_output))