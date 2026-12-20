import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense

# a) Tải dữ liệu MNIST từ Keras (Cách 2 - điểm tối đa), hiển thị ảnh đầu tiên & in kích thước
(X_train, y_train), (X_test, y_test) = mnist.load_data()
print("Kích thước ảnh đầu tiên:", X_train[0].shape)
plt.imshow(X_train[0], cmap="gray")
plt.title(f"Label: {y_train[0]}")
plt.show()

# b) Chuẩn hóa kích thước về (28, 28, 1) cho Conv2D và chuẩn hóa pixel về [0, 1]
X_train = X_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# c) Chuyển nhãn về dạng one-hot vector (10 lớp: 0-9)
y_train = to_categorical(y_train, 10)
y_test  = to_categorical(y_test, 10)

# d) Xây dựng model CNN đúng cấu trúc đề bài
model = Sequential([
    Conv2D(64, kernel_size=3, activation="relu", input_shape=(28, 28, 1)),
    Conv2D(32, kernel_size=3, activation="relu"),
    Flatten(),
    Dense(10, activation="softmax")
])
model.summary()  # Kiểm tra khớp 100% bảng Output Shape của đề

# Biên dịch & huấn luyện mô hình
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=3, batch_size=128)

# e) Test mô hình cho 5 hình ảnh đầu tiên trong bộ test
probs = model.predict(X_test[:5])
y_pred = np.argmax(probs, axis=1)
y_true = np.argmax(y_test[:5], axis=1)

print("Dự đoán 5 ảnh đầu:", y_pred)
print("Nhãn thật 5 ảnh đầu:", y_true)
