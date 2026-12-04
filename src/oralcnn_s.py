# OralCNN-S: CNN đơn giản cho phân loại tổn thương khoang miệng (Healthy / OPMD / OC)
# Rút gọn từ OralCNN-B, dựa trên các thành phần trong slide T8:
# Conv2D + ReLU -> MaxPooling2D -> Flatten -> Dense -> Softmax (viết kiểu Sequential như LeNet-5)
# Bổ sung: BatchNormalization sau mỗi Conv (Conv -> BN -> ReLU -> MaxPool)
#   - giúp huấn luyện ổn định, bớt nhạy với learning rate và khởi tạo trọng số
#   - Conv dùng use_bias=False vì BN đã có tham số dịch beta (bias của Conv trở nên thừa)
from tensorflow.keras import layers, models, optimizers

IMG_SIZE = 224
NUM_CLASSES = 3


def build_oralcnn_s(img_size=IMG_SIZE, num_classes=NUM_CLASSES,
                    use_bn=True, use_dropout=True, learning_rate=1e-3):
    model = models.Sequential(name="OralCNN_S_BN" if use_bn else "OralCNN_S")
    model.add(layers.Input(shape=(img_size, img_size, 3)))
    model.add(layers.Rescaling(1.0 / 255))  # chuẩn hóa /255 như slide

    # 5 khối: Conv 3x3 (padding='same') -> [BN] -> ReLU -> MaxPool 2x2
    for filters in [16, 32, 64, 64, 64]:
        if use_bn:
            model.add(layers.Conv2D(filters, (3, 3), padding="same", use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation("relu"))
        else:
            model.add(layers.Conv2D(filters, (3, 3), activation="relu", padding="same"))
        model.add(layers.MaxPooling2D((2, 2)))
    # 224 -> 112 -> 56 -> 28 -> 14 -> 7  => 7x7x64

    model.add(layers.Flatten())                        # 3136
    model.add(layers.Dense(64, activation="relu"))     # tầng FC ẩn
    if use_dropout:
        model.add(layers.Dropout(0.3))                 # kế thừa từ OralCNN-B (tùy chọn)
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(optimizer=optimizers.Adam(learning_rate=learning_rate),
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    model = build_oralcnn_s()          # bản có BN (mặc định)
    model.summary()
    # Bản không BN để so sánh (ablation): build_oralcnn_s(use_bn=False)
