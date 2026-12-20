# ==================== PHẦN 0: KHUNG DÙNG CHUNG (HỌC THUỘC) ====================
import os, re, time, random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_recall_curve, mean_absolute_error, mean_squared_error
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def set_seed(seed=42):
    # Cố định seed để kết quả lặp lại giống nhau giữa các lần chạy
    random.seed(seed); np.random.seed(seed); keras.utils.set_random_seed(seed)

def make_opt(name="adam", lr=1e-3, wd=0.0, clip=None):
    # Tạo nhanh optimizer: adam / sgd / momentum (+ weight_decay, clipnorm)
    kw = {"learning_rate": lr}
    if clip: kw["clipnorm"] = clip
    if wd > 0: kw["weight_decay"] = wd
    if name == "sgd": return keras.optimizers.SGD(**kw)
    if name == "momentum": return keras.optimizers.SGD(momentum=0.9, **kw)
    return keras.optimizers.Adam(**kw)

def fit_clf(model, Xtr, ytr, Xva, yva, epochs=10, lr=1e-3, bs=64, pat=3,
            opt="adam", wd=0.0, clip=None, ckpt="best.keras"):
    # Khung train phân loại chuẩn (nhãn số nguyên 0..C-1 -> sparse_categorical_crossentropy)
    model.compile(optimizer=make_opt(opt, lr, wd, clip),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [callbacks.EarlyStopping("val_loss", patience=pat, restore_best_weights=True)]
    if ckpt: cbs.append(callbacks.ModelCheckpoint(ckpt, "val_loss", save_best_only=True))
    return model.fit(Xtr, ytr, validation_data=(Xva, yva),
                     epochs=epochs, batch_size=bs, callbacks=cbs, verbose=1)

def fit_reg(model, Xtr, ytr, Xva, yva, epochs=15, lr=1e-3, bs=128, pat=4, clip=None):
    # Khung train hồi quy chuỗi thời gian (MSE + theo dõi MAE)
    model.compile(optimizer=make_opt("adam", lr, clip=clip), loss="mse", metrics=["mae"])
    cbs = [callbacks.EarlyStopping("val_loss", patience=pat, restore_best_weights=True)]
    return model.fit(Xtr, ytr, validation_data=(Xva, yva),
                     epochs=epochs, batch_size=bs, callbacks=cbs, verbose=1)

def build_cnn(shape=(28, 28, 1), n_cls=10, blocks=2, base=32, head="flatten", drop=0.25, aug=False):
    # Khung CNN linh hoạt cho cả CNN Phần 1 & Phần 2 (chỉ đổi blocks, base, head, drop, aug)
    m = models.Sequential([layers.Input(shape=shape)])
    if aug:  # Augmentation tự động chỉ chạy khi train, tắt khi val/test
        m.add(layers.RandomFlip("horizontal"))
        m.add(layers.RandomTranslation(0.08, 0.08))
    for i in range(blocks):
        c = base * (2 ** i)
        m.add(layers.Conv2D(c, 3, padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.Conv2D(c, 3, padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D(2))
        if drop > 0: m.add(layers.Dropout(drop))
    m.add(layers.GlobalAveragePooling2D() if head == "gap" else layers.Flatten())
    m.add(layers.Dense(128, activation="relu"))
    if drop > 0: m.add(layers.Dropout(0.5))
    m.add(layers.Dense(n_cls, activation="softmax"))
    return m

def build_ts_model(W, F, H=64, cell="lstm", n_layers=1, out_dim=1):
    # Khung MLP / RNN / LSTM / GRU cho chuỗi thời gian (RNN Phần 1)
    m = models.Sequential([layers.Input(shape=(W, F))])
    if cell == "mlp":
        m.add(layers.Flatten()); m.add(layers.Dense(H, activation="relu"))
    else:
        cls = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}[cell]
        for i in range(n_layers):
            m.add(cls(H, return_sequences=(i < n_layers - 1)))
    m.add(layers.Dense(out_dim))
    return m

class AdditiveAttention(layers.Layer):
    # Attention cộng: s_t = v^T tanh(W h_t + b), che vị trí đệm (<pad>) bằng -1e4
    def __init__(self, dim):
        super().__init__()
        self.W = layers.Dense(dim, activation="tanh")
        self.v = layers.Dense(1, use_bias=False)

    def call(self, out, mask=None):
        s = tf.squeeze(self.v(self.W(out)), axis=-1)   # (B, T)
        if mask is not None:
            s = tf.where(mask, s, tf.fill(tf.shape(s), -1e4))
        w = tf.nn.softmax(s, axis=1)                    # (B, T) trọng số chú ý
        z = tf.reduce_sum(out * w[:, :, None], axis=1)  # (B, D) vector câu
        return z, w

def build_text_rnn(V, n_cls=2, E=128, H=64, cell="lstm", bi=True,
                   pool="attn", mask_zero=True, drop=0.3, return_attn=False):
    # Khung chuẩn RNN Văn bản (RNN Phần 2): Embedding -> RNN/LSTM/GRU -> Pool/Attn -> Dense
    inp = layers.Input(shape=(None,), dtype="int32")
    x = layers.Embedding(V, E, mask_zero=mask_zero)(inp)
    x = layers.Dropout(drop)(x)
    cls = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}[cell]
    rnn = cls(H, return_sequences=(pool in ["mean", "attn"]))
    out = layers.Bidirectional(rnn)(x) if bi else rnn(x)

    w = None
    if pool == "attn":
        mask = tf.not_equal(inp, 0) if mask_zero else None
        z, w = AdditiveAttention(H * (2 if bi else 1))(out, mask=mask)
    elif pool == "mean":
        m = tf.cast(tf.not_equal(inp, 0), tf.float32)[:, :, None]
        z = tf.reduce_sum(out * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)
    else:  # pool == "last"
        z = out
    logits = layers.Dense(n_cls, activation="softmax")(layers.Dropout(drop)(z))
    return models.Model(inp, [logits, w] if return_attn else logits)

# ==================== PHẦN 1: CNN PHẦN 1 (10 BÀI TẬP) ====================
def load_fmnist_npz(path="../data/fashion_mnist.npz"):
    # Nạp fashion_mnist.npz (nếu thiếu file thì tự fallback sang keras.datasets)
    if os.path.exists(path):
        d = np.load(path)
        return (d["X_train"], d["y_train"]), (d["X_val"], d["y_val"]), (d["X_test"], d["y_test"])
    (Xtr, ytr), (Xte, yte) = keras.datasets.fashion_mnist.load_data()
    return (Xtr[:20000], ytr[:20000]), (Xtr[20000:25000], ytr[20000:25000]), (Xte, yte)

def cnn1_bai01(path="../data/fashion_mnist.npz"):
    # Bài 1: Nạp dữ liệu, thống kê kích thước/cân bằng lớp, vẽ lưới 20 ảnh (2 ảnh/lớp)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_fmnist_npz(path)
    print(f"Train:{Xtr.shape} Val:{Xva.shape} Test:{Xte.shape} | dtype:{Xtr.dtype}")
    print("Số ảnh mỗi lớp (train):", dict(zip(*np.unique(ytr, return_counts=True))))
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for c in range(10):
        idx = np.where(ytr == c)[0][:2]
        for r, i in enumerate(idx):
            axes[r, c].imshow(Xtr[i], cmap="gray"); axes[r, c].axis("off")
            if r == 0: axes[r, c].set_title(str(c))
    plt.tight_layout(); plt.savefig("dapan_p1_bai01.png"); plt.show()

def cnn1_bai02(path="../data/fashion_mnist.npz"):
    # Bài 2: Tính mean/std CHỈ trên train (tránh rò rỉ), áp cho test, vẽ histogram
    (Xtr, _), _, (Xte, _) = load_fmnist_npz(path)
    Xtr_01, Xte_01 = Xtr / 255.0, Xte / 255.0
    mean, std = Xtr_01.mean(), Xtr_01.std()
    Xtr_n, Xte_n = (Xtr_01 - mean) / std, (Xte_01 - mean) / std
    print(f"Train mean/std: {Xtr_n.mean():.4f}/{Xtr_n.std():.4f} | Test: {Xte_n.mean():.4f}/{Xte_n.std():.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].hist(Xtr_01.ravel(), bins=30); ax[0].set_title("Trước chuẩn hóa")
    ax[1].hist(Xtr_n.ravel(), bins=30);  ax[1].set_title("Sau chuẩn hóa")
    plt.show()

def cnn1_bai03():
    # Bài 3: Đếm tham số và xem bảng kích thước tensor từng lớp của MLP, CNN_S, CNN_M
    mlp = models.Sequential([layers.Input((28, 28, 1)), layers.Flatten(),
                             layers.Dense(256, "relu"), layers.Dense(128, "relu"), layers.Dense(10, "softmax")])
    cnn_s = models.Sequential([layers.Input((28, 28, 1)),
                               layers.Conv2D(16, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
                               layers.Conv2D(32, 3, padding="same", activation="relu"), layers.MaxPooling2D(2),
                               layers.Flatten(), layers.Dense(10, "softmax")])
    cnn_m = build_cnn((28, 28, 1), 10, blocks=2, base=32, head="flatten")
    for name, m in [("MLP", mlp), ("CNN_S", cnn_s), ("CNN_M", cnn_m)]:
        print(f"=== {name}: {m.count_params():,} tham số ==="); m.summary()

def cnn1_bai04():
    # Bài 4: Quét 12 cấu hình (blocks x base x head), lọc mô hình <= 300.000 tham số
    for b in [2, 3]:
        for base in [8, 16, 32]:
            for head in ["flatten", "gap"]:
                p = build_cnn((28, 28, 1), 10, blocks=b, base=base, head=head).count_params()
                ok = "OK" if p <= 300_000 else "VƯỢT"
                print(f"blocks={b} base={base:2d} head={head:7s} -> {p:8,} params [{ok}]")

def cnn1_bai05(Xtr, ytr):
    # Bài 5: LR range test - tăng dần lr từ 1e-6 đến 1.0 sau mỗi batch và vẽ loss
    model = build_cnn(Xtr.shape[1:], 10, blocks=2, base=16)
    lrs, losses, lr = [], [], 1e-6
    opt = keras.optimizers.Adam(lr)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    ds = tf.data.Dataset.from_tensor_slices((Xtr[:6400], ytr[:6400])).batch(64)
    for xb, yb in ds:
        opt.learning_rate.assign(lr)
        with tf.GradientTape() as tape:
            loss = loss_fn(yb, model(xb, training=True))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        lrs.append(lr); losses.append(float(loss))
        if float(loss) > 4.0: break  # Dừng khi loss bùng nổ
        lr *= 1.15
    plt.semilogx(lrs, losses); plt.xlabel("LR (log)"); plt.ylabel("Loss"); plt.title("LR Range Test"); plt.show()

def cnn1_bai06(Xtr, ytr, Xva, yva):
    # Bài 6: So sánh 3 optimizer trên 6.000 ảnh, 3 epoch
    cfgs = [("sgd", 1e-2), ("momentum", 1e-2), ("adam", 1e-3)]
    for opt, lr in cfgs:
        set_seed(42)
        m = build_cnn(Xtr.shape[1:], 10, blocks=2, base=32)
        h = fit_clf(m, Xtr[:6000], ytr[:6000], Xva, yva, epochs=3, lr=lr, bs=128, opt=opt, ckpt=None).history
        print(f"{opt:8s} | ep1_val={h['val_accuracy'][0]:.4f} | best_val={max(h['val_accuracy']):.4f}")
        plt.plot(h["val_accuracy"], label=opt)
    plt.legend(); plt.title("So sánh Optimizer"); plt.show()

def cnn1_bai07(Xtr, ytr, Xva, yva):
    # Bài 7: Ảnh hưởng của batch size {32, 128, 512} trong 3 epoch
    for bs in [32, 128, 512]:
        set_seed(42); t0 = time.time()
        m = build_cnn(Xtr.shape[1:], 10, blocks=2, base=32)
        h = fit_clf(m, Xtr[:6000], ytr[:6000], Xva, yva, epochs=3, lr=1e-3, bs=bs, ckpt=None).history
        steps = int(np.ceil(6000 / bs))
        print(f"bs={bs:3d} | steps/ep={steps:3d} | {(time.time()-t0)/3:.1f}s/ep | val_acc={max(h['val_accuracy']):.4f}")

def cnn1_bai08(Xtr, ytr, Xva, yva):
    # Bài 8: Chống quá khớp trên 2.000 ảnh (10 epoch) với 4 cấu hình
    cfgs = [("Co_so", False, 0.0), ("+Aug", True, 0.0), ("+Drop", False, 0.25), ("+Aug+Drop", True, 0.25)]
    for name, aug, dr in cfgs:
        set_seed(42)
        m = build_cnn(Xtr.shape[1:], 10, blocks=2, base=32, drop=dr, aug=aug)
        h = fit_clf(m, Xtr[:2000], ytr[:2000], Xva, yva, epochs=10, lr=1e-3, bs=64, pat=10, ckpt=None).history
        tr_a, va_a = h["accuracy"][-1], h["val_accuracy"][-1]
        print(f"{name:10s} | tr={tr_a:.4f} va={va_a:.4f} gap={tr_a-va_a:+.4f}")
        plt.plot(h["val_accuracy"], label=name)
    plt.legend(); plt.title("Chống quá khớp (2000 ảnh)"); plt.show()

def cnn1_bai09(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 9: Grid search lr x weight_decay trên 8.000 ảnh -> chọn best theo val -> đo test
    best_acc, best_cfg, best_m = -1, None, None
    for lr in [3e-4, 1e-3]:
        for wd in [0.0, 1e-4]:
            set_seed(42)
            m = build_cnn(Xtr.shape[1:], 10, blocks=2, base=32)
            h = fit_clf(m, Xtr[:8000], ytr[:8000], Xva, yva, epochs=4, lr=lr, wd=wd, bs=128, ckpt=None).history
            va = max(h["val_accuracy"])
            print(f"lr={lr} wd={wd} -> val_acc={va:.4f}")
            if va > best_acc: best_acc, best_cfg, best_m = va, (lr, wd), m
    print("Best theo val:", best_cfg, "| TEST acc:", best_m.evaluate(Xte, yte, verbose=0)[1])

def cnn1_bai10(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 10: Mô hình cuối (<=500k params, early stopping), báo cáo test + 2 cặp nhầm nhiều nhất
    set_seed(42); t0 = time.time()
    m = build_cnn(Xtr.shape[1:], 10, blocks=2, base=32, head="gap", drop=0.25)
    fit_clf(m, Xtr, ytr, Xva, yva, epochs=12, lr=1e-3, bs=128, pat=3, ckpt="cnn1_best.keras")
    yp = np.argmax(m.predict(Xte, verbose=0), axis=1)
    cm = confusion_matrix(yte, yp)
    np.fill_diagonal(cm, 0)  # Xóa đường chéo để tìm cặp nhầm nhiều nhất
    pairs = sorted([(cm[i, j], i, j) for i in range(10) for j in range(10)], reverse=True)[:2]
    print(f"Params: {m.count_params():,} | Time: {time.time()-t0:.1f}s | Test Acc: {(yp==yte).mean():.4f}")
    print("2 cặp nhầm nhiều nhất (số ảnh, thật, đoán):", pairs)

# ==================== PHẦN 2: CNN PHẦN 2 (10 BÀI TẬP) ====================
def load_folder_arrays(folder, img_size=(32, 32)):
    # Đọc toàn bộ ảnh từ thư mục folder/<class>/*.jpg thành numpy array (gọn, dễ stratify)
    ds = keras.utils.image_dataset_from_directory(folder, image_size=img_size, batch_size=256, shuffle=False)
    X = np.concatenate([x.numpy() for x, _ in ds]) / 255.0
    y = np.concatenate([y.numpy() for _, y in ds])
    return X.astype("float32"), y.astype("int32"), ds.class_names

def cnn2_bai01(train_dir="../data/vehicles/train"):
    # Bài 1: Nạp thư mục ảnh, in danh sách lớp, class_to_idx, số ảnh/lớp, vẽ lưới 24 ảnh (6/lớp)
    X, y, names = load_folder_arrays(train_dir)
    print("Classes:", names, "| class_to_idx:", {c: i for i, c in enumerate(names)})
    print("Số ảnh mỗi lớp:", {names[i]: int((y == i).sum()) for i in range(len(names))})
    fig, axes = plt.subplots(len(names), 6, figsize=(9, 6))
    for r, c in enumerate(names):
        for k, idx in enumerate(np.where(y == r)[0][:6]):
            axes[r, k].imshow(X[idx]); axes[r, k].axis("off")
            if k == 0: axes[r, k].set_title(c)
    plt.tight_layout(); plt.show()

def cnn2_bai02(X, y, names):
    # Bài 2: Chia train/val phân tầng 20% (seed=42), kiểm tra tỉ lệ & không giao nhau
    idx = np.arange(len(y))
    tr_i, va_i = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    assert len(set(tr_i) & set(va_i)) == 0, "Trùng dữ liệu train-val!"
    for i, c in enumerate(names):
        nt, nv = (y[tr_i] == i).sum(), (y[va_i] == i).sum()
        print(f"{c:12s} | train={nt} val={nv} ({nv/(nt+nv)*100:.1f}% val)")
    return tr_i, va_i

def cnn2_bai03(img):
    # Bài 3: Pipeline augment (chỉ dùng cho train; KHÔNG VerticalFlip) & vẽ 8 biến thể
    aug = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.12, 0.12),
        layers.RandomContrast(0.2)
    ])
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax in axes.ravel():
        out = aug(img[None, ...], training=True)[0].numpy()
        ax.imshow(np.clip(out, 0, 1)); ax.axis("off")
    plt.suptitle("8 biến thể tăng cường"); plt.show()

def cnn2_bai04(model, Xtr, ytr, epochs=5, lr=1e-3, bs=64):
    # Bài 4: Vòng lặp huấn luyện thủ công bằng tf.GradientTape (5 bước lõi)
    opt = keras.optimizers.Adam(lr)
    loss_fn = keras.losses.SparseCategoricalCrossentropy()
    ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).shuffle(len(ytr)).batch(bs)
    for ep in range(1, epochs + 1):
        losses = []
        for xb, yb in ds:
            with tf.GradientTape() as tape:
                out = model(xb, training=True)         # 1. Lan truyền xuôi (bật Dropout/BN)
                loss = loss_fn(yb, out)                # 2. Tính hàm mất mát
            grads = tape.gradient(loss, model.trainable_variables)  # 3. Lan truyền ngược
            opt.apply_gradients(zip(grads, model.trainable_variables))  # 4. Cập nhật trọng số
            losses.append(float(loss))
        print(f"Ep {ep} | train_loss={np.mean(losses):.4f}")

def cnn2_bai05(Xtr, ytr, Xva, yva, Xte, yte, n_cls=4):
    # Bài 5: Early stopping (patience=4) & so sánh test acc của epoch cuối vs best checkpoint
    set_seed(42)
    m = build_cnn(Xtr.shape[1:], n_cls, blocks=3, base=32, head="gap", aug=True)
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [callbacks.ModelCheckpoint("best_v.keras", "val_accuracy", save_best_only=True),
           callbacks.EarlyStopping("val_accuracy", patience=4, restore_best_weights=False)]
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=20, batch_size=64, callbacks=cbs)
    acc_last = m.evaluate(Xte, yte, verbose=0)[1]
    best_m = keras.models.load_model("best_v.keras")
    acc_best = best_m.evaluate(Xte, yte, verbose=0)[1]
    print(f"Test Acc cuối={acc_last:.4f} | Test Acc best checkpoint={acc_best:.4f}")

def cnn2_bai06(Xtr, ytr, Xva, yva, n_cls=4):
    # Bài 6: Chẩn đoán 3 tình huống: (A) chuẩn, (B) 60 ảnh/lớp tắt aug/drop, (C) lr=0.2
    idx60 = np.concatenate([np.where(ytr == c)[0][:60] for c in range(n_cls)])
    cases = [
        ("A_chuan",   Xtr,        ytr,        1e-3, True,  0.25),
        ("B_overfit", Xtr[idx60], ytr[idx60], 1e-3, False, 0.0),
        ("C_diverge", Xtr,        ytr,        0.2,  False, 0.0),
    ]
    for name, xt, yt, lr, aug, dr in cases:
        set_seed(42)
        m = build_cnn(Xtr.shape[1:], n_cls, blocks=2, base=16, head="gap", drop=dr, aug=aug)
        h = fit_clf(m, xt, yt, Xva, yva, epochs=12, lr=lr, bs=64, pat=12, ckpt=None).history
        plt.plot(h["accuracy"], "--", label=f"{name}_tr"); plt.plot(h["val_accuracy"], label=f"{name}_va")
    plt.legend(); plt.title("Chẩn đoán 3 đường cong học"); plt.show()

def cnn2_bai07(model, Xte, yte, names):
    # Bài 7: Confusion matrix, Precision/Recall/F1 từng lớp + 8 ảnh sai tự tin nhất
    probs = model.predict(Xte, verbose=0)
    yp = np.argmax(probs, axis=1)
    print(classification_report(yte, yp, target_names=names, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yte, yp))
    wrong = np.where(yp != yte)[0]
    top8 = wrong[np.argsort(-probs[wrong].max(axis=1))][:8]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, i in zip(axes.ravel(), top8):
        ax.imshow(Xte[i]); ax.axis("off")
        ax.set_title(f"{names[yte[i]]}->{names[yp[i]]} ({probs[i, yp[i]]:.0%})")
    plt.tight_layout(); plt.show()

def cnn2_bai08(Xtr, ytr, Xva, yva, Xte, yte, n_cls=4):
    # Bài 8: Transfer Learning với 150 ảnh/lớp: (1) Từ đầu, (2) Feature Extraction, (3) Fine-tuning 2 GĐ
    idx = np.concatenate([np.where(ytr == c)[0][:150] for c in range(n_cls)])
    Xt, yt = Xtr[idx], ytr[idx]
    # Resize về 96x96 cho MobileNetV2 (hoặc dùng backbone tự train từ animals)
    rz = lambda a: tf.image.resize(a, (96, 96)).numpy()
    Xt96, Xv96, Xte96 = rz(Xt), rz(Xva), rz(Xte)

    # 1. Huấn luyện từ đầu
    m1 = build_cnn(Xt.shape[1:], n_cls, blocks=3, base=32, head="gap", aug=True)
    fit_clf(m1, Xt, yt, Xva, yva, epochs=15, lr=1e-3, ckpt=None)
    print("Từ đầu       | Test Acc:", m1.evaluate(Xte, yte, verbose=0)[1])

    # 2. Feature extraction (đóng băng backbone)
    base = keras.applications.MobileNetV2((96, 96, 3), include_top=False, weights="imagenet")
    base.trainable = False
    m2 = models.Sequential([base, layers.GlobalAveragePooling2D(), layers.Dense(n_cls, "softmax")])
    fit_clf(m2, Xt96, yt, Xv96, yva, epochs=8, lr=1e-3, ckpt=None)
    print("Feature Ext  | Test Acc:", m2.evaluate(Xte96, yte, verbose=0)[1])

    # 3. Fine-tuning giai đoạn 2 (mở khóa toàn bộ với lr nhỏ hơn 10 lần: 1e-4)
    base.trainable = True
    fit_clf(m2, Xt96, yt, Xv96, yva, epochs=7, lr=1e-4, ckpt=None)
    print("Fine-tuning  | Test Acc:", m2.evaluate(Xte96, yte, verbose=0)[1])

def cnn2_bai09_gradcam(model, img, last_conv_name=None):
    # Bài 9: Grad-CAM siêu ngắn bằng tf.GradientTape trên lớp Conv2D cuối cùng
    if last_conv_name is None:
        last_conv_name = [l.name for l in model.layers if isinstance(l, layers.Conv2D)][-1]
    grad_m = models.Model(model.inputs, [model.get_layer(last_conv_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_m(img[None, ...], training=False)
        cls = int(tf.argmax(preds[0]))
        score = preds[:, cls]
    grads = tape.gradient(score, conv_out)              # d(score)/d(conv_out)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))           # Trung bình theo không gian
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * w, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    cam_big = tf.image.resize(cam[..., None], img.shape[:2]).numpy().squeeze()
    plt.imshow(img); plt.imshow(cam_big, cmap="jet", alpha=0.45); plt.axis("off"); plt.show()
    return cam_big, cls

def cnn2_bai10(Xtr, ytr, Xva, yva, Xte, yte, names):
    # Bài 10: Tổng hợp 200 ảnh/lớp + báo cáo CM + Grad-CAM
    idx = np.concatenate([np.where(ytr == c)[0][:200] for c in range(len(names))])
    m = build_cnn(Xtr.shape[1:], len(names), blocks=3, base=32, head="gap", drop=0.25, aug=True)
    fit_clf(m, Xtr[idx], ytr[idx], Xva, yva, epochs=20, lr=1e-3, bs=64, pat=5, ckpt="cnn2_b10.keras")
    cnn2_bai07(m, Xte, yte, names)
    cnn2_bai09_gradcam(m, Xte[0])

# ==================== PHẦN 3: RNN PHẦN 1 (10 BÀI TẬP) ====================
def rnn1_bai01(F=7, H=32):
    # Bài 1: Công thức & kiểm chứng số tham số mạng hồi quy 2 lớp (RNN, GRU, LSTM) + Dense(1)
    # Lớp 1: g*[H*(F + H) + H] (Keras dùng 1 bias/cổng; nếu 2 bias như PyTorch thì +2H)
    # Lớp 2: g*[H*(H + H) + H] (đầu vào lớp 2 là H thay vì F)
    for name, g in [("rnn", 1), ("gru", 3), ("lstm", 4)]:
        m = build_ts_model(W=10, F=F, H=H, cell=name, n_layers=2, out_dim=1)
        print(f"{name.upper():4s} (2 lớp + Dense(1)) | Keras count_params = {m.count_params():,}")

def rnn1_bai02_make_windows(series, window=48, horizon=1, target_col=0):
    # Bài 2: Tự viết hàm cắt cửa sổ trượt bằng NumPy: M = N - window - horizon + 1
    N = len(series)
    M = N - window - horizon + 1
    X = np.array([series[i:i+window] for i in range(M)], dtype="float32")
    Y = np.array([series[i+window:i+window+horizon, target_col] for i in range(M)], dtype="float32")
    return X, Y

def rnn1_bai03_baselines(y_series, test_start):
    # Bài 3: 5 mô hình cơ sở trên tập test (không học) -> MAE & RMSE
    y = y_series[test_start:]
    preds = {
        "1_gio_truoc":  y_series[test_start-1 : -1],
        "2_hom_qua24h": y_series[test_start-24 : -24],
        "3_tuan_168h":  y_series[test_start-168 : -168],
        "4_tb_7ngay":   np.mean([y_series[test_start-24*k : -24*k] for k in range(1, 8)], axis=0),
    }
    preds["5_tb_1va4"] = 0.5 * (preds["1_gio_truoc"] + preds["4_tb_7ngay"])
    for k, p in preds.items():
        print(f"{k:14s} | MAE={mean_absolute_error(y, p):.4f} | RMSE={np.sqrt(mean_squared_error(y, p)):.4f}")

class ManualGRU(layers.Layer):
    # Bài 4: Cài đặt GRU từ đầu bằng phép toán tensor (r: reset, z: update, n: candidate)
    def __init__(self, H):
        super().__init__(); self.H = H
    def build(self, input_shape):
        F = input_shape[-1]
        self.W = self.add_weight((F, 3 * self.H), initializer="glorot_uniform")
        self.U = self.add_weight((self.H, 3 * self.H), initializer="orthogonal")
        self.b = self.add_weight((3 * self.H,), initializer="zeros")
    def call(self, x):
        B, T = tf.shape(x)[0], x.shape[1]
        h = tf.zeros((B, self.H))
        hs = []
        for t in range(T):
            xr, xz, xn = tf.split(x[:, t] @ self.W + self.b, 3, axis=-1)
            hr, hz, hn = tf.split(h @ self.U, 3, axis=-1)
            r = tf.sigmoid(xr + hr)
            z = tf.sigmoid(xz + hz)
            n = tf.tanh(xn + r * hn)
            h = (1.0 - z) * n + z * h
            hs.append(h)
        return tf.stack(hs, axis=1)

def rnn1_bai05_leakage(data_7feat, n_tr, n_va, W=48):
    # Bài 5: So sánh (a) không chuẩn hóa, (b) z-score train (ĐÚNG), (c) z-score toàn bộ (RÒ RỈ)
    modes = {
        "a_khong_chuan_hoa": (0.0, 1.0),
        "b_zscore_train":    (data_7feat[:n_tr].mean(0), data_7feat[:n_tr].std(0) + 1e-7),
        "c_zscore_toan_bo":  (data_7feat.mean(0),        data_7feat.std(0) + 1e-7),
    }
    for name, (mu, sd) in modes.items():
        set_seed(42)
        s = (data_7feat - mu) / sd
        Xtr, ytr = rnn1_bai02_make_windows(s[:n_tr], W, 1)
        Xva, yva = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 1)
        m = build_ts_model(W, s.shape[1], H=64, cell="lstm")
        fit_reg(m, Xtr, ytr, Xva, yva, epochs=15, lr=1e-3, bs=128, pat=3)
        sd0 = sd[0] if np.ndim(sd) else sd
        mu0 = mu[0] if np.ndim(mu) else mu
        pred_kw = m.predict(Xva, verbose=0) * sd0 + mu0
        true_kw = yva * sd0 + mu0
        print(f"{name:18s} | Val MAE (kW) = {mean_absolute_error(true_kw, pred_kw):.4f}")

def rnn1_bai06_clipping(Xtr, ytr, Xva, yva):
    # Bài 6: Bùng nổ gradient trên SimpleRNN (W=96, H=64, SGD momentum 0.9) & vai trò clipping
    for tag, lr, clip in [("no_clip_0.05", 0.05, None), ("clip1_0.05", 0.05, 1.0), ("clip1_0.01", 0.01, 1.0)]:
        set_seed(42)
        m = build_ts_model(Xtr.shape[1], Xtr.shape[2], H=64, cell="rnn")
        opt = keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
        loss_fn = keras.losses.MeanSquaredError()
        ds = tf.data.Dataset.from_tensor_slices((Xtr, ytr)).shuffle(1000).batch(128)
        gmax_list = []
        for ep in range(1, 9):
            gmax = 0.0
            for xb, yb in ds:
                with tf.GradientTape() as tape:
                    loss = loss_fn(yb, m(xb, training=True))
                grads = tape.gradient(loss, m.trainable_variables)
                gnorm = float(tf.linalg.global_norm(grads))
                gmax = max(gmax, gnorm)
                if clip: grads, _ = tf.clip_by_global_norm(grads, clip)
                opt.apply_gradients(zip(grads, m.trainable_variables))
            va_loss = float(loss_fn(yva, m(Xva, training=False)))
            gmax_list.append(gmax)
            print(f"[{tag}] ep={ep} val_mse={va_loss:.4f} grad_norm_max={gmax:.2e}")
        plt.semilogy(gmax_list, label=tag)
    plt.legend(); plt.title("Max Gradient Norm (log)"); plt.show()

def rnn1_bai07_multiseed(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 7: Chạy lặp 3 seed (0, 1, 2) cho LSTM và MLP -> báo cáo mean ± std (ddof=1)
    for cell in ["mlp", "lstm"]:
        va_maes, te_maes = [], []
        for s in [0, 1, 2]:
            set_seed(s)
            m = build_ts_model(Xtr.shape[1], Xtr.shape[2], H=64, cell=cell)
            fit_reg(m, Xtr, ytr, Xva, yva, epochs=15, lr=1e-3, bs=128, pat=3)
            va_maes.append(mean_absolute_error(yva, m.predict(Xva, verbose=0)))
            te_maes.append(mean_absolute_error(yte, m.predict(Xte, verbose=0)))
        print(f"{cell.upper():4s} | Val MAE: {np.mean(va_maes):.4f} ± {np.std(va_maes, ddof=1):.4f} "
              f"| Test MAE: {np.mean(te_maes):.4f} ± {np.std(te_maes, ddof=1):.4f}")

def rnn1_bai08_24h(series_1d, n_tr, n_va, W=72):
    # Bài 8: Dự báo 24 giờ tới - Trực tiếp (horizon=24) vs Đệ quy (lặp 1 bước 24 lần)
    s = series_1d.reshape(-1, 1)
    # (a) Trực tiếp: 1 mô hình ra 24 giá trị
    Xtr24, ytr24 = rnn1_bai02_make_windows(s[:n_tr], W, 24)
    Xva24, yva24 = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 24)
    Xte24, yte24 = rnn1_bai02_make_windows(s[n_va-W:], W, 24)
    m_dir = build_ts_model(W, 1, H=64, cell="lstm", out_dim=24)
    fit_reg(m_dir, Xtr24, ytr24, Xva24, yva24, epochs=10)
    pred_dir = m_dir.predict(Xte24[::24], verbose=0)

    # (b) Đệ quy: mô hình 1 bước lặp 24 lần
    Xtr1, ytr1 = rnn1_bai02_make_windows(s[:n_tr], W, 1)
    Xva1, yva1 = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 1)
    m_rec = build_ts_model(W, 1, H=64, cell="lstm", out_dim=1)
    fit_reg(m_rec, Xtr1, ytr1, Xva1, yva1, epochs=10)
    win = Xte24[::24].copy(); preds = []
    for _ in range(24):
        p = m_rec.predict(win, verbose=0)              # (N, 1)
        preds.append(p)
        win = np.concatenate([win[:, 1:, :], p[:, None, :]], axis=1)
    pred_rec = np.concatenate(preds, axis=1)

    y_true = yte24[::24]
    plt.plot(np.abs(pred_dir - y_true).mean(0), label="Trực tiếp (24 out)")
    plt.plot(np.abs(pred_rec - y_true).mean(0), label="Đệ quy (lặp 1 bước)")
    plt.xlabel("Tầm dự báo h (giờ)"); plt.ylabel("MAE"); plt.legend(); plt.show()

def rnn1_bai09_temperature(csv_path="../data/daily_min_temperatures.csv", W=14):
    # Bài 9: Áp dụng trọn quy trình cho chuỗi nhiệt độ ngày (chia 70/15/15 + sin/cos mùa + Ridge/MLP/LSTM/GRU)
    df = pd.read_csv(csv_path)
    y_raw = df.iloc[:, -1].values.astype("float32")
    day = np.arange(len(y_raw))
    feats = np.stack([y_raw, np.sin(2*np.pi*day/365.25), np.cos(2*np.pi*day/365.25)], axis=1)
    n1, n2 = int(0.7 * len(df)), int(0.85 * len(df))
    mu, sd = feats[:n1].mean(0), feats[:n1].std(0) + 1e-7
    s = (feats - mu) / sd
    Xtr, ytr = rnn1_bai02_make_windows(s[:n1], W, 1)
    Xva, yva = rnn1_bai02_make_windows(s[n1-W:n2], W, 1)
    Xte, yte = rnn1_bai02_make_windows(s[n2-W:], W, 1)
    # Baseline Ridge
    ridge = Ridge().fit(Xtr.reshape(len(Xtr), -1), ytr.ravel())
    p_r = ridge.predict(Xte.reshape(len(Xte), -1)) * sd[0] + mu[0]
    print(f"Ridge | Test MAE = {mean_absolute_error(yte.ravel()*sd[0]+mu[0], p_r):.4f}")
    for cell in ["mlp", "lstm", "gru"]:
        set_seed(42)
        m = build_ts_model(W, s.shape[1], H=32, cell=cell)
        fit_reg(m, Xtr, ytr, Xva, yva, epochs=20, lr=1e-3, bs=64, pat=5)
        p = m.predict(Xte, verbose=0).ravel() * sd[0] + mu[0]
        print(f"{cell.upper():5s} | Test MAE = {mean_absolute_error(yte.ravel()*sd[0]+mu[0], p):.4f}")

class Seq2SeqForecaster(models.Model):
    # Bài 10: Mô hình Encoder-Decoder LSTM cho dự báo 24 giờ (có teacher forcing p=0.5 khi train)
    def __init__(self, H=64, horizon=24):
        super().__init__()
        self.horizon = horizon
        self.enc = layers.LSTM(H, return_state=True)
        self.dec_cell = layers.LSTMCell(H)
        self.fc = layers.Dense(1)

    def call(self, x, y_true=None, tf_prob=0.0):
        _, h, c = self.enc(x)                          # Encoder đọc chuỗi quá khứ -> (h, c)
        inp = x[:, -1, :1]                             # Bước đầu của decoder = giá trị giờ cuối
        outs = []
        for t in range(self.horizon):
            h, [h, c] = self.dec_cell(inp, states=[h, c])
            pred = self.fc(h)                          # (B, 1)
            outs.append(pred)
            use_true = (y_true is not None) and (random.random() < tf_prob)
            inp = y_true[:, t:t+1] if use_true else pred
        return tf.concat(outs, axis=1)                 # (B, 24)

# ==================== PHẦN 4: RNN PHẦN 2 (10 BÀI TẬP) ====================
def load_reviews_csv(base_dir="../data/reviews"):
    dtr = pd.read_csv(os.path.join(base_dir, "train.csv"))
    dva = pd.read_csv(os.path.join(base_dir, "val.csv"))
    dte = pd.read_csv(os.path.join(base_dir, "test.csv"))
    return dtr, dva, dte

def tok_vn(s):
    # Giữ nguyên dấu "_" cho từ ghép tiếng Việt (đồ_ăn, phục_vụ)
    return re.findall(r"[\w_]+", str(s).lower())

def prep_text_data(dtr, dva, dte, min_freq=2, max_len=200, trunc="post"):
    # Xây từ điển CHỈ trên tập train theo ngưỡng min_freq -> mã hóa & đệm
    cnt = Counter(w for s in dtr["text"] for w in tok_vn(s))
    vocab = [w for w, c in cnt.items() if c >= min_freq]
    stoi = {w: i + 2 for i, w in enumerate(vocab)}     # 0=<pad>, 1=<unk>
    enc = lambda col: pad_sequences(
        [[stoi.get(w, 1) for w in tok_vn(s)] or [1] for s in col],
        maxlen=max_len, padding="post", truncating=trunc)
    return (enc(dtr["text"]), dtr["label"].values,
            enc(dva["text"]), dva["label"].values,
            enc(dte["text"]), dte["label"].values, stoi)

def rnn2_bai01_stats(dtr):
    # Bài 1: Thống kê mô tả từng lớp (số câu, TB, trung vị, >200 token, top 15 từ, % mất khi cắt 200)
    stops = {"và", "là", "có", "của", "rất", "quán", "mình", "ăn", "cũng", "nhưng", "thì", "được", "không"}
    for lab in [0, 1]:
        sub = dtr[dtr["label"] == lab]["text"]
        toks = [tok_vn(s) for s in sub]
        lens = np.array([len(t) for t in toks])
        top15 = Counter(w for t in toks for w in t if w not in stops).most_common(15)
        print(f"Lớp {lab}: n={len(lens)} | mean={lens.mean():.1f} | med={np.median(lens):.0f} | >200={(lens>200).mean()*100:.1f}%")
        print("  Top-15:", [w for w, _ in top15])
    all_lens = np.array([len(tok_vn(s)) for s in dtr["text"]])
    lost_tok = np.maximum(all_lens - 200, 0).sum() / all_lens.sum()
    print(f"Cắt max_len=200: mất {(all_lens>200).mean()*100:.2f}% câu | mất {lost_tok*100:.2f}% token")

def rnn2_bai02_vocab_oov(dtr, dte, E=128):
    # Bài 2: Từ điển |V|, OOV theo token & type trên test, số tham số & dung lượng MB của Embedding
    cnt_tr = Counter(w for s in dtr["text"] for w in tok_vn(s))
    te_toks = [w for s in dte["text"] for w in tok_vn(s)]
    te_types = set(te_toks)
    for mf in [1, 2, 5]:
        V_set = {w for w, c in cnt_tr.items() if c >= mf}
        V = len(V_set) + 2
        oov_tok = sum(w not in V_set for w in te_toks) / len(te_toks)
        oov_type = sum(w not in V_set for w in te_types) / len(te_types)
        mb = (V * E * 4) / (1024 ** 2)                 # float32 = 4 byte
        print(f"min_freq={mf} | |V|={V:6,} | OOV_tok={oov_tok*100:.2f}% | OOV_type={oov_type*100:.2f}% | Emb={V*E:,} ({mb:.2f} MB)")

def rnn2_bai03_count_params(V=13476, E=128, H=64):
    # Bài 3: Kiểm chứng số tham số mô hình gốc Embedding -> BiLSTM -> Attention -> Dense(2)
    m = build_text_rnn(V, n_cls=2, E=E, H=H, cell="lstm", bi=True, pool="attn")
    m.summary()
    emb_p = V * E
    print(f"Tỉ trọng Embedding = {emb_p / m.count_params() * 100:.1f}% tổng tham số")

def rnn2_bai04_maxlen(dtr, dva, dte):
    # Bài 4: Ảnh hưởng của max_len {32, 64, 128, 256} đến val acc & thời gian/epoch
    accs, times = [], []
    for ml in [32, 64, 128, 256]:
        set_seed(42)
        Xtr, ytr, Xva, yva, _, _, stoi = prep_text_data(dtr, dva, dte, max_len=ml)
        m = build_text_rnn(len(stoi) + 2, cell="lstm", bi=True, pool="attn")
        t0 = time.time()
        h = fit_clf(m, Xtr, ytr, Xva, yva, epochs=4, lr=2e-3, bs=64, clip=1.0, ckpt=None).history
        accs.append(max(h["val_accuracy"])); times.append((time.time() - t0) / len(h["loss"]))
        print(f"max_len={ml:3d} | val_acc={accs[-1]:.4f} | {times[-1]:.1f}s/ep")
    plt.plot([32, 64, 128, 256], accs, "o-"); plt.xlabel("max_len"); plt.ylabel("Val Acc"); plt.show()

def rnn2_bai05_masking(dtr, dva, dte):
    # Bài 5: LSTM 1 chiều gộp last - so sánh KHÔNG mask (<pad> nhiễu) vs CÓ mask_zero=True
    Xtr, ytr, Xva, yva, _, _, stoi = prep_text_data(dtr, dva, dte, max_len=200)
    for mask in [False, True]:
        set_seed(42); t0 = time.time()
        m = build_text_rnn(len(stoi) + 2, cell="lstm", bi=False, pool="last", mask_zero=mask)
        h = fit_clf(m, Xtr, ytr, Xva, yva, epochs=6, lr=2e-3, bs=64, clip=1.0, ckpt=None).history
        print(f"mask_zero={str(mask):5s} | ep1={h['val_accuracy'][0]:.4f} | best={max(h['val_accuracy']):.4f} | {(time.time()-t0)/len(h['loss']):.1f}s/ep")

def rnn2_bai06_truncate(dtr, dva, dte):
    # Bài 6: Cắt đầu (giữ 48 token đầu: trunc='post') vs cắt cuối (giữ 48 token cuối: trunc='pre')
    for mode, desc in [("post", "Giữ 48 token ĐẦU"), ("pre", "Giữ 48 token CUỐI")]:
        set_seed(42)
        Xtr, ytr, Xva, yva, _, _, stoi = prep_text_data(dtr, dva, dte, max_len=48, trunc=mode)
        m = build_text_rnn(len(stoi) + 2, cell="lstm", bi=True, pool="attn")
        h = fit_clf(m, Xtr, ytr, Xva, yva, epochs=5, lr=2e-3, bs=64, clip=1.0, ckpt=None).history
        print(f"{desc:20s} | best_val_acc={max(h['val_accuracy']):.4f}")

def rnn2_bai07_threshold(model, Xva, yva, Xte, yte, target_recall=0.95):
    # Bài 7: Chọn ngưỡng theta LỚN NHẤT trên val sao cho Recall lớp tiêu cực (nhãn 0) >= 0.95
    p_va_neg = model.predict(Xva, verbose=0)[:, 0]     # P(tiêu cực)
    yva_neg = (yva == 0).astype(int)
    best_th = 0.01
    for th in np.linspace(0.01, 0.99, 99):
        pred = (p_va_neg >= th).astype(int)
        rec = (pred & yva_neg).sum() / max(yva_neg.sum(), 1)
        if rec >= target_recall: best_th = th

    p_te_neg = model.predict(Xte, verbose=0)[:, 0]
    yte_neg = (yte == 0).astype(int)
    for th in [0.5, best_th]:
        pred = (p_te_neg >= th).astype(int)
        tp = (pred & yte_neg).sum()
        print(f"theta={th:.2f} | P={tp/max(pred.sum(),1):.4f} | R={tp/yte_neg.sum():.4f} | Gắn cờ={pred.mean()*100:.1f}%")
    pr, rc, _ = precision_recall_curve(yte_neg, p_te_neg)
    plt.plot(rc, pr); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve (Tiêu cực)"); plt.show()

def rnn2_bai08_checklist(model, stoi, max_len=200):
    # Bài 8: Kiểm thử hành vi (MFT, DIR, INV) với câu tự viết đã tách từ bằng "_"
    def prob_pos(texts):
        X = pad_sequences([[stoi.get(w, 1) for w in tok_vn(s)] or [1] for s in texts], maxlen=max_len, padding="post")
        return model.predict(X, verbose=0)[:, 1]

    mft = [("đồ_ăn rất ngon phục_vụ nhiệt_tình", 1), ("chẳng có gì để chê", 1),
           ("không phải là không ngon", 1), ("món ăn ngon nhưng nhân_viên quá tệ", 0)]
    ps = prob_pos([t for t, _ in mft])
    print("MFT:", [(t, f"P(+)={p:.3f}", "OK" if (p>=0.5)==y else "FAIL") for (t, y), p in zip(mft, ps)])

    p_base, p_neg = prob_pos(["đồ_ăn ngon", "đồ_ăn không ngon"])
    print(f"DIR (thêm 'không'): {p_base:.3f} -> {p_neg:.3f} | {'OK' if p_base - p_neg >= 0.05 else 'FAIL'}")

    p1, p2 = prob_pos(["quán phở rất ngon", "quán bún rất ngon"])
    print(f"INV (đổi tên món): {p1:.3f} vs {p2:.3f} | {'OK' if (p1>=0.5)==(p2>=0.5) else 'FAIL'}")

def rnn2_bai09_attn_vs_occlusion(attn_model, Xte_100):
    # Bài 9: So sánh bản đồ Attention vs Occlusion (bỏ từng từ) bằng tương quan Spearman + xóa top-3
    sp_list, drop_att, drop_occ, drop_rnd = [], [], [], []
    for x in Xte_100:
        L = int((x != 0).sum())
        if L < 5: continue
        probs, w = attn_model.predict(x[None, :], verbose=0)
        cls, p0 = int(np.argmax(probs[0])), float(np.max(probs[0]))
        att_w = w[0, :L]
        # Occlusion: lần lượt che từng từ bằng <unk>=1 và đo mức giảm xác suất
        X_occ = np.repeat(x[None, :], L, axis=0)
        X_occ[np.arange(L), np.arange(L)] = 1
        occ_w = p0 - attn_model.predict(X_occ, verbose=0)[0][:, cls]
        r = spearmanr(att_w, occ_w).statistic
        if not np.isnan(r): sp_list.append(r)
        # Phép thử xóa 3 từ quan trọng nhất
        for idx, bag in [(np.argsort(-att_w)[:3], drop_att), (np.argsort(-occ_w)[:3], drop_occ),
                         (np.random.choice(L, 3, replace=False), drop_rnd)]:
            x2 = x.copy(); x2[idx] = 1
            bag.append(p0 - float(attn_model.predict(x2[None, :], verbose=0)[0][0, cls]))
    print(f"Spearman TB={np.mean(sp_list):.3f} | Drop top-3: Attn={np.mean(drop_att):.3f}, Occ={np.mean(drop_occ):.3f}, Rnd={np.mean(drop_rnd):.3f}")

def rnn2_bai10_language_model(dtr, dva, seq_len=35, epochs=4):
    # Bài 10: Mô hình ngôn ngữ LSTM 2 lớp (E=128, H=256) sinh đánh giá tích cực + Perplexity
    pos_tr = dtr[dtr["label"] == 1]["text"]
    pos_va = dva[dva["label"] == 1]["text"]
    cnt = Counter(w for s in pos_tr for w in tok_vn(s))
    itos = ["<pad>", "<unk>", "<eos>"] + [w for w, c in cnt.items() if c >= 2]
    stoi = {w: i for i, w in enumerate(itos)}; V = len(itos)

    def to_xy(texts):
        stream = [stoi.get(w, 1) for s in texts for w in (tok_vn(s) + ["<eos>"])]
        n = (len(stream) - 1) // seq_len * seq_len
        arr = np.array(stream[:n+1], dtype="int32")
        return arr[:-1].reshape(-1, seq_len), arr[1:].reshape(-1, seq_len)

    Xtr, ytr = to_xy(pos_tr); Xva, yva = to_xy(pos_va)
    lm = models.Sequential([
        layers.Embedding(V, 128),
        layers.LSTM(256, return_sequences=True),
        layers.LSTM(256, return_sequences=True),
        layers.Dense(V)                                # Logits (chưa softmax)
    ])
    lm.compile(make_opt("adam", 2e-3, clip=1.0), keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    h = lm.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=64).history
    print(f"Val Perplexity = {np.exp(h['val_loss'][-1]):.1f} (Đoán đều = {V})")

    # Sinh văn bản từ câu mồi với nhiệt độ T = 0.5 / 1.0 / 1.5
    for T in [0.5, 1.0, 1.5]:
        ids = [stoi.get(w, 1) for w in tok_vn("quán này")]
        for _ in range(15):
            logits = lm(np.array([ids[-seq_len:]]), training=False)[0, -1] / T
            nxt = int(tf.random.categorical(logits[None, :], 1)[0, 0])
            ids.append(nxt)
            if nxt == 2: break
        print(f"T={T}:", " ".join(itos[i] for i in ids))

if __name__ == "__main__":
    set_seed(42)
    # --- Ví dụ chạy nhanh kiểm tra cấu trúc ---
    cnn1_bai04()   # Quét 12 cấu hình CNN theo ràng buộc <= 300k tham số
    rnn1_bai01()   # Đếm tham số RNN / GRU / LSTM 2 lớp
    rnn2_bai03_count_params()  # Kiểm chứng số tham số BiLSTM + Attention
