# ==================== PHẦN 0: KHUNG DÙNG CHUNG PYTORCH (HỌC THUỘC) ====================
import os, re, time, random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_recall_curve, mean_absolute_error, mean_squared_error
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms, models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    # Cố định seed cho Python, NumPy và PyTorch để lặp lại được kết quả
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def count_params(model):
    # Đếm tổng số tham số huấn luyện được
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def layer_summary(model, input_shape=(1, 1, 28, 28)):
    # In kích thước đầu ra và số tham số từng lớp (CNN Phần 1 - Bài 3)
    x = torch.zeros(input_shape, device=DEVICE)
    hooks = []
    def reg(name, mod):
        def fn(m, inp, out):
            p = sum(t.numel() for t in m.parameters())
            print(f"{name:24s} | out={str(tuple(out.shape)):20s} | params={p:,}")
        hooks.append(mod.register_forward_hook(fn))
    for n, m in model.named_modules():
        if len(list(m.children())) == 0: reg(n, m)
    with torch.no_grad(): model.to(DEVICE).eval()(x)
    for h in hooks: h.remove()
    print(f"TỔNG THAM SỐ: {count_params(model):,}")

def make_opt(model, name="adam", lr=1e-3, wd=0.0):
    if name == "sgd": return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd)
    if name == "momentum": return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

def _fwd(model, batch):
    # Tự nhận diện batch 2 phần tử (CNN / TS: x, y) hay 3 phần tử (RNN Text: x, lens, y)
    if len(batch) == 2:
        return model(batch[0].to(DEVICE)), batch[1].to(DEVICE)
    return model(batch[0].to(DEVICE), batch[1].to(DEVICE)), batch[2].to(DEVICE)

def train_one_epoch(model, loader, crit, opt, clip=None, is_clf=True):
    # 6 dòng lõi huấn luyện PyTorch bắt buộc thuộc
    model.train()                               # Bật Dropout, BatchNorm
    loss_sum, ok, n, gmax = 0.0, 0, 0, 0.0
    for batch in loader:
        opt.zero_grad()                         # 1. Xóa gradient cũ
        out, y = _fwd(model, batch)             # 2. Lan truyền xuôi
        loss = crit(out, y)                     # 3. Tính loss
        loss.backward()                         # 4. Lan truyền ngược
        gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), clip if clip else 1e9))
        gmax = max(gmax, gnorm)
        opt.step()                              # 5. Cập nhật trọng số
        bs = y.size(0); loss_sum += loss.item() * bs; n += bs
        if is_clf: ok += (out.argmax(1) == y).sum().item()
    return loss_sum / n, (ok / n if is_clf else 0.0), gmax

@torch.no_grad()
def eval_loop(model, loader, crit, is_clf=True):
    # Đánh giá không tính gradient + tắt Dropout/BatchNorm
    model.eval()
    loss_sum, n, yt, yp, probs = 0.0, 0, [], [], []
    for batch in loader:
        out, y = _fwd(model, batch)
        bs = y.size(0); loss_sum += crit(out, y).item() * bs; n += bs
        yt.append(y.cpu().numpy())
        if is_clf:
            probs.append(F.softmax(out, dim=1).cpu().numpy())
            yp.append(out.argmax(1).cpu().numpy())
        else:
            yp.append(out.cpu().numpy())
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    if is_clf:
        return loss_sum / n, float((yt == yp).mean()), yt, yp, np.concatenate(probs)
    return loss_sum / n, float(mean_absolute_error(yt.ravel(), yp.ravel())), yt, yp, None

def fit_model(model, tr_ld, va_ld, epochs=10, lr=1e-3, pat=3, opt_name="adam",
              wd=0.0, clip=None, is_clf=True, ckpt="best.pt", restore_best=True):
    # Khung fit dùng chung: Early Stopping + Best Checkpoint theo val_loss
    model.to(DEVICE)
    crit = nn.CrossEntropyLoss() if is_clf else nn.MSELoss()
    opt = make_opt(model, opt_name, lr, wd)
    best, wait = float("inf"), 0
    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": [], "gmax": []}

    for ep in range(1, epochs + 1):
        tl, ta, gm = train_one_epoch(model, tr_ld, crit, opt, clip, is_clf)
        vl, va, _, _, _ = eval_loop(model, va_ld, crit, is_clf)
        hist["tr_loss"].append(tl); hist["tr_acc"].append(ta)
        hist["va_loss"].append(vl); hist["va_acc"].append(va); hist["gmax"].append(gm)
        if vl < best - 1e-6:
            best, wait = vl, 0
            if ckpt: torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
            if wait >= pat: break
    if restore_best and ckpt and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return hist

class SimpleCNN(nn.Module):
    # Khung CNN linh hoạt cho cả CNN Phần 1 & Phần 2 (đổi in_ch, blocks, base, head, drop)
    def __init__(self, in_ch=1, n_cls=10, blocks=2, base=32, head="flatten", drop=0.25, img_size=28):
        super().__init__()
        mods, c_in = [], in_ch
        for i in range(blocks):
            c = base * (2 ** i)
            mods += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                     nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(),
                     nn.MaxPool2d(2)]
            if drop > 0: mods.append(nn.Dropout2d(drop))
            c_in = c
        self.features = nn.Sequential(*mods)
        s = img_size // (2 ** blocks)
        feat_dim = c_in if head == "gap" else c_in * s * s
        pool = nn.AdaptiveAvgPool2d(1) if head == "gap" else nn.Identity()
        self.head = nn.Sequential(
            pool, nn.Flatten(), nn.Linear(feat_dim, 128), nn.ReLU(),
            nn.Dropout(0.5 if drop > 0 else 0.0), nn.Linear(128, n_cls)
        )
    def forward(self, x): return self.head(self.features(x))

class TSModel(nn.Module):
    # Khung MLP / RNN / LSTM / GRU cho chuỗi thời gian (RNN Phần 1)
    def __init__(self, W, F, H=64, cell="lstm", n_layers=1, out_dim=1):
        super().__init__(); self.cell = cell
        if cell == "mlp":
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(W * F, H), nn.ReLU(), nn.Linear(H, out_dim))
        else:
            cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
            self.rnn = cls(F, H, num_layers=n_layers, batch_first=True)
            self.fc = nn.Linear(H, out_dim)
    def forward(self, x):
        if self.cell == "mlp": return self.net(x)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])

class TextRNN(nn.Module):
    # Khung chuẩn RNN Văn bản (RNN Phần 2): Embedding -> RNN/LSTM/GRU -> Mask Pool/Attn -> Linear
    def __init__(self, V, n_cls=2, E=128, H=64, cell="lstm", bi=True, pool="attn", pack=False, drop=0.3):
        super().__init__()
        self.cell, self.bi, self.pool, self.pack = cell, bi, pool, pack
        self.emb = nn.Embedding(V, E, padding_idx=0)
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = cls(E, H, batch_first=True, bidirectional=bi)
        D = H * (2 if bi else 1)
        self.att = nn.Sequential(nn.Linear(D, D), nn.Tanh(), nn.Linear(D, 1, bias=False))
        self.drop = nn.Dropout(drop); self.fc = nn.Linear(D, n_cls)

    def forward(self, x, lens, return_attn=False):
        B, T = x.shape
        e = self.drop(self.emb(x))
        if self.pack:
            pk = nn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
            out_pk, hN = self.rnn(pk)
            out, _ = nn.utils.rnn.pad_packed_sequence(out_pk, batch_first=True, total_length=T)
        else:
            out, hN = self.rnn(e)
        mask = torch.arange(T, device=x.device)[None, :] < lens[:, None]  # True = token thật
        w = None
        if self.pool == "last":
            if self.pack:
                h = hN[0] if self.cell == "lstm" else hN
                z = torch.cat([h[-2], h[-1]], 1) if self.bi else h[-1]
            else:
                z = out[:, -1]                   # Cố ý lấy cuối tensor để test lỗi padding ở Bài 5
        elif self.pool == "mean":
            z = (out * mask[..., None]).sum(1) / lens[:, None].clamp(min=1).float()
        else:  # "attn"
            s = self.att(out).squeeze(-1).masked_fill(~mask, -1e4)
            w = F.softmax(s, dim=1)
            z = (out * w[..., None]).sum(1)
        logits = self.fc(self.drop(z))
        return (logits, w) if return_attn else logits

# ==================== PHẦN 1: CNN PHẦN 1 (10 BÀI TẬP) ====================
def load_fmnist_npz(path="../data/fashion_mnist.npz"):
    d = np.load(path)
    return (d["X_train"], d["y_train"]), (d["X_val"], d["y_val"]), (d["X_test"], d["y_test"])

def _to_nchw_loader(X, y, bs=128, shuffle=False):
    # Chuyển (N, 28, 28) -> (N, 1, 28, 28) float32 chuẩn PyTorch
    xt = torch.tensor(X, dtype=torch.float32)
    if xt.ndim == 3: xt = xt.unsqueeze(1)
    return DataLoader(TensorDataset(xt, torch.tensor(y, dtype=torch.long)), batch_size=bs, shuffle=shuffle)

def cnn1_bai01(path="../data/fashion_mnist.npz"):
    # Bài 1: Nạp fashion_mnist.npz, thống kê cân bằng lớp, vẽ 20 ảnh (2/lớp)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_fmnist_npz(path)
    print(f"Train:{Xtr.shape} Val:{Xva.shape} Test:{Xte.shape} | dtype:{Xtr.dtype}")
    print("Số ảnh/lớp:", dict(zip(*np.unique(ytr, return_counts=True))))
    fig, axes = plt.subplots(2, 10, figsize=(12, 3))
    for c in range(10):
        for r, i in enumerate(np.where(ytr == c)[0][:2]):
            axes[r, c].imshow(Xtr[i], cmap="gray"); axes[r, c].axis("off")
    plt.tight_layout(); plt.savefig("dapan_p1_bai01.png"); plt.show()

def cnn1_bai02(path="../data/fashion_mnist.npz"):
    # Bài 2: Tính mean/std CHỈ trên train (sau chia 255), áp cho test, vẽ histogram
    (Xtr, _), _, (Xte, _) = load_fmnist_npz(path)
    Xtr01, Xte01 = Xtr / 255.0, Xte / 255.0
    mean, std = Xtr01.mean(), Xtr01.std()
    Xtr_n, Xte_n = (Xtr01 - mean) / std, (Xte01 - mean) / std
    print(f"Train:{Xtr_n.mean():.4f}/{Xtr_n.std():.4f} | Test:{Xte_n.mean():.4f}/{Xte_n.std():.4f}")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].hist(Xtr01.ravel(), bins=30); ax[0].set_title("Trước")
    ax[1].hist(Xtr_n.ravel(), bins=30); ax[1].set_title("Sau chuẩn hóa")
    plt.show()

def cnn1_bai03():
    # Bài 3: Đếm tham số và bảng kích thước tensor của MLP, CNN_S, CNN_M
    mlp = nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10))
    cnn_s = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                          nn.Flatten(), nn.Linear(32 * 7 * 7, 10))
    cnn_m = SimpleCNN(1, 10, blocks=2, base=32, head="flatten", img_size=28)
    for name, m in [("MLP", mlp), ("CNN_S", cnn_s), ("CNN_M", cnn_m)]:
        print(f"=== {name} ==="); layer_summary(m, (1, 1, 28, 28))

def cnn1_bai04():
    # Bài 4: Quét 12 cấu hình (blocks x base x head), đánh dấu cấu hình <= 300.000 tham số
    for b in [2, 3]:
        for base in [8, 16, 32]:
            for head in ["flatten", "gap"]:
                p = count_params(SimpleCNN(1, 10, blocks=b, base=base, head=head, img_size=28))
                print(f"blocks={b} base={base:2d} head={head:7s} -> {p:8,} [{'OK' if p <= 300_000 else 'VƯỢT'}]")

def cnn1_bai05(Xtr, ytr):
    # Bài 5: LR range test (quét 1e-6 -> 1.0 theo từng batch)
    m = SimpleCNN(1, 10, blocks=2, base=16).to(DEVICE).train()
    opt = torch.optim.Adam(m.parameters(), lr=1e-6)
    crit = nn.CrossEntropyLoss()
    lrs, losses, lr = [], [], 1e-6
    for xb, yb in _to_nchw_loader(Xtr[:6400], ytr[:6400], bs=64, shuffle=True):
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(); loss = crit(m(xb.to(DEVICE)), yb.to(DEVICE))
        loss.backward(); opt.step()
        lrs.append(lr); losses.append(loss.item())
        if loss.item() > 4.0: break
        lr *= 1.15
    plt.semilogx(lrs, losses); plt.xlabel("LR (log)"); plt.ylabel("Loss"); plt.title("LR Range Test"); plt.show()

def cnn1_bai06(Xtr, ytr, Xva, yva):
    # Bài 6: So sánh SGD / SGD momentum / Adam trên 6.000 ảnh, 3 epoch
    tr_ld = _to_nchw_loader(Xtr[:6000], ytr[:6000], bs=128, shuffle=True)
    va_ld = _to_nchw_loader(Xva, yva, bs=128)
    for opt_name, lr in [("sgd", 1e-2), ("momentum", 1e-2), ("adam", 1e-3)]:
        set_seed(42)
        m = SimpleCNN(1, 10, blocks=2, base=32)
        h = fit_model(m, tr_ld, va_ld, epochs=3, lr=lr, opt_name=opt_name, ckpt=None)
        print(f"{opt_name:8s} | ep1={h['va_acc'][0]:.4f} | best={max(h['va_acc']):.4f}")
        plt.plot(h["va_acc"], label=opt_name)
    plt.legend(); plt.title("So sánh Optimizer"); plt.show()

def cnn1_bai07(Xtr, ytr, Xva, yva):
    # Bài 7: Ảnh hưởng batch size {32, 128, 512} trong 3 epoch
    va_ld = _to_nchw_loader(Xva, yva, bs=128)
    for bs in [32, 128, 512]:
        set_seed(42); t0 = time.time()
        tr_ld = _to_nchw_loader(Xtr[:6000], ytr[:6000], bs=bs, shuffle=True)
        h = fit_model(SimpleCNN(1, 10, blocks=2, base=32), tr_ld, va_ld, epochs=3, lr=1e-3, ckpt=None)
        print(f"bs={bs:3d} | steps/ep={len(tr_ld):3d} | {(time.time()-t0)/3:.1f}s/ep | val={max(h['va_acc']):.4f}")

class AugGrayDS(Dataset):
    # Dataset tự viết để gắn RandomCrop(28, padding=2) + RandomHorizontalFlip cho Bài 8
    def __init__(self, X, y, aug=False):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
        self.tf = transforms.Compose([transforms.RandomCrop(28, padding=2), transforms.RandomHorizontalFlip()]) if aug else None
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = self.X[i]
        return (self.tf(x) if self.tf else x), self.y[i]

def cnn1_bai08(Xtr, ytr, Xva, yva):
    # Bài 8: Chống quá khớp trên 2.000 ảnh (10 epoch) với 4 cấu hình
    va_ld = _to_nchw_loader(Xva, yva, bs=128)
    for name, aug, dr in [("Co_so", False, 0.0), ("+Aug", True, 0.0), ("+Drop", False, 0.25), ("+Aug+Drop", True, 0.25)]:
        set_seed(42)
        tr_ld = DataLoader(AugGrayDS(Xtr[:2000], ytr[:2000], aug=aug), batch_size=64, shuffle=True)
        h = fit_model(SimpleCNN(1, 10, blocks=2, base=32, drop=dr), tr_ld, va_ld, epochs=10, lr=1e-3, pat=10, ckpt=None)
        print(f"{name:10s} | tr={h['tr_acc'][-1]:.4f} va={h['va_acc'][-1]:.4f} gap={h['tr_acc'][-1]-h['va_acc'][-1]:+.4f}")
        plt.plot(h["va_acc"], label=name)
    plt.legend(); plt.title("Chống quá khớp (2000 ảnh)"); plt.show()

def cnn1_bai09(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 9: Grid search lr x weight_decay (8.000 ảnh, 4 epoch) -> chọn best trên val -> đo test
    tr_ld, va_ld, te_ld = _to_nchw_loader(Xtr[:8000], ytr[:8000], 128, True), _to_nchw_loader(Xva, yva, 128), _to_nchw_loader(Xte, yte, 128)
    best_va, best_cfg, best_m = -1, None, None
    for lr in [3e-4, 1e-3]:
        for wd in [0.0, 1e-4]:
            set_seed(42)
            m = SimpleCNN(1, 10, blocks=2, base=32)
            h = fit_model(m, tr_ld, va_ld, epochs=4, lr=lr, wd=wd, ckpt=None)
            va = max(h["va_acc"]); print(f"lr={lr} wd={wd} -> val={va:.4f}")
            if va > best_va: best_va, best_cfg, best_m = va, (lr, wd), m
    _, te_acc, _, _, _ = eval_loop(best_m, te_ld, nn.CrossEntropyLoss())
    print("Best theo val:", best_cfg, f"| TEST acc: {te_acc:.4f}")

def cnn1_bai10(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 10: Chọn mô hình cuối <=500k params, early stopping, in 2 cặp lớp nhầm nhiều nhất
    set_seed(42); t0 = time.time()
    tr_ld, va_ld, te_ld = _to_nchw_loader(Xtr, ytr, 128, True), _to_nchw_loader(Xva, yva, 128), _to_nchw_loader(Xte, yte, 128)
    m = SimpleCNN(1, 10, blocks=2, base=32, head="gap", drop=0.25)
    h = fit_model(m, tr_ld, va_ld, epochs=12, lr=1e-3, pat=3, ckpt="cnn1_best.pt")
    _, te_acc, yt, yp, _ = eval_loop(m, te_ld, nn.CrossEntropyLoss())
    cm = confusion_matrix(yt, yp); np.fill_diagonal(cm, 0)
    pairs = sorted([(cm[i, j], i, j) for i in range(10) for j in range(10)], reverse=True)[:2]
    print(f"Params:{count_params(m):,} | Time:{time.time()-t0:.1f}s | Val:{max(h['va_acc']):.4f} | Test:{te_acc:.4f}")
    print("2 cặp nhầm nhất (số ảnh, thật, đoán):", pairs)

# ==================== PHẦN 2: CNN PHẦN 2 (10 BÀI TẬP) ====================
MEAN_VEH, STD_VEH = [0.5012, 0.5089, 0.5188], [0.2596, 0.2586, 0.2739]

def get_veh_transforms(img_size=32, aug=True):
    tf_eval = transforms.Compose([transforms.Resize((img_size, img_size)), transforms.ToTensor(),
                                  transforms.Normalize(MEAN_VEH, STD_VEH)])
    tf_tr = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),                 # KHÔNG dùng RandomVerticalFlip cho xe/máy bay
        transforms.RandomCrop(img_size, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN_VEH, STD_VEH)
    ]) if aug else tf_eval
    return tf_tr, tf_eval

def cnn2_bai01(train_dir="../data/vehicles/train"):
    # Bài 1: Nạp ImageFolder, in classes, class_to_idx, số ảnh/lớp, vẽ lưới 24 ảnh (6/lớp)
    ds = datasets.ImageFolder(train_dir)
    print("Classes:", ds.classes, "| class_to_idx:", ds.class_to_idx)
    print("Số ảnh/lớp:", Counter(ds.targets))
    fig, axes = plt.subplots(len(ds.classes), 6, figsize=(9, 6))
    for r, c in enumerate(ds.classes):
        idxs = [i for i, y in enumerate(ds.targets) if y == r][:6]
        for k, idx in enumerate(idxs):
            axes[r, k].imshow(ds[idx][0]); axes[r, k].axis("off")
            if k == 0: axes[r, k].set_title(c)
    plt.tight_layout(); plt.show()

def cnn2_bai02(train_dir="../data/vehicles/train"):
    # Bài 2: Chia train/val phân tầng 20% (seed=42), kiểm tra không giao nhau & đúng tỉ lệ
    ds = datasets.ImageFolder(train_dir)
    idx = np.arange(len(ds))
    tr_i, va_i = train_test_split(idx, test_size=0.2, stratify=ds.targets, random_state=42)
    assert len(set(tr_i) & set(va_i)) == 0, "Trùng ảnh train-val!"
    y = np.array(ds.targets)
    for i, c in enumerate(ds.classes):
        nt, nv = (y[tr_i] == i).sum(), (y[va_i] == i).sum()
        print(f"{c:12s} | train={nt} val={nv} ({nv/(nt+nv)*100:.1f}%)")
    return tr_i, va_i

def cnn2_bai03(pil_img):
    # Bài 3: Vẽ 8 biến thể augment của cùng 1 ảnh PIL
    tf_aug = transforms.Compose([transforms.Resize((32, 32)), transforms.RandomHorizontalFlip(),
                                 transforms.RandomCrop(32, padding=4), transforms.ColorJitter(0.2, 0.2)])
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax in axes.ravel(): ax.imshow(tf_aug(pil_img)); ax.axis("off")
    plt.suptitle("8 biến thể tăng cường"); plt.show()

def cnn2_bai04(model, tr_ld, epochs=5, lr=1e-3):
    # Bài 4: Điền đủ 3 dòng lõi (zero_grad, backward, step) và chạy 5 epoch
    model.to(DEVICE)
    crit, opt = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        model.train(); tot, n = 0.0, 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()                     # (1) Xóa gradient cũ
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()                     # (2) Lan truyền ngược
            opt.step()                          # (3) Cập nhật trọng số
            tot += loss.item() * yb.size(0); n += yb.size(0)
        print(f"Ep {ep} | train_loss={tot/n:.4f}")

def cnn2_bai05(tr_ld, va_ld, te_ld, n_cls=4):
    # Bài 5: Early stopping (patience=4), so sánh test acc epoch cuối vs checkpoint tốt nhất
    set_seed(42)
    m = SimpleCNN(3, n_cls, blocks=3, base=32, head="gap", img_size=32)
    fit_model(m, tr_ld, va_ld, epochs=20, lr=1e-3, pat=4, ckpt="veh_best.pt", restore_best=False)
    _, acc_last, _, _, _ = eval_loop(m, te_ld, nn.CrossEntropyLoss())
    m.load_state_dict(torch.load("veh_best.pt", map_location=DEVICE))
    _, acc_best, _, _, _ = eval_loop(m, te_ld, nn.CrossEntropyLoss())
    print(f"Test Acc cuối={acc_last:.4f} | Test Acc best checkpoint={acc_best:.4f}")

def cnn2_bai06(data_dir="../data/vehicles"):
    # Bài 6: Chẩn đoán 3 đường cong học: (A) chuẩn, (B) 60 ảnh/lớp tắt aug/drop, (C) lr=0.2
    tf_tr, tf_ev = get_veh_transforms(32, aug=True)
    full_tr = datasets.ImageFolder(f"{data_dir}/train", transform=tf_tr)
    full_ev = datasets.ImageFolder(f"{data_dir}/train", transform=tf_ev)
    tr_i, va_i = train_test_split(np.arange(len(full_tr)), test_size=0.2, stratify=full_tr.targets, random_state=42)
    y = np.array(full_tr.targets)
    i60 = np.concatenate([tr_i[y[tr_i] == c][:60] for c in range(len(full_tr.classes))])
    va_ld = DataLoader(Subset(full_ev, va_i), 64)
    cases = [("A_chuan", full_tr, tr_i, 1e-3, 0.25), ("B_overfit", full_ev, i60, 1e-3, 0.0), ("C_diverge", full_ev, tr_i, 0.2, 0.0)]
    for name, ds_use, idxs, lr, dr in cases:
        set_seed(42)
        h = fit_model(SimpleCNN(3, len(full_tr.classes), 2, 16, "gap", dr, 32),
                      DataLoader(Subset(ds_use, idxs), 64, shuffle=True), va_ld, epochs=12, lr=lr, pat=12, ckpt=None)
        plt.plot(h["tr_acc"], "--", label=f"{name}_tr"); plt.plot(h["va_acc"], label=f"{name}_va")
    plt.legend(); plt.title("3 tình huống đường cong học"); plt.show()

def cnn2_bai07(model, te_ld, names):
    # Bài 7: Confusion matrix, Precision/Recall/F1 từng lớp + 8 ảnh sai tự tin nhất
    _, acc, yt, yp, probs = eval_loop(model, te_ld, nn.CrossEntropyLoss())
    print(f"Test Acc: {acc*100:.2f}%")
    print(classification_report(yt, yp, target_names=names, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yt, yp))
    wrong = np.where(yp != yt)[0]
    top8 = wrong[np.argsort(-probs[wrong].max(axis=1))][:8]
    print("Top-8 chỉ số ảnh sai tự tin nhất:", top8)
    return top8

def cnn2_bai08(data_dir="../data/vehicles"):
    # Bài 8: Transfer learning với 150 ảnh/lớp: Từ đầu vs Feature Extraction vs Fine-tuning 2 GĐ
    tf_tr, tf_ev = get_veh_transforms(32, aug=True)
    ds_tr = datasets.ImageFolder(f"{data_dir}/train", transform=tf_tr)
    ds_ev = datasets.ImageFolder(f"{data_dir}/train", transform=tf_ev)
    ds_te = datasets.ImageFolder(f"{data_dir}/test",  transform=tf_ev)
    n_cls = len(ds_tr.classes)
    tr_i, va_i = train_test_split(np.arange(len(ds_tr)), test_size=0.2, stratify=ds_tr.targets, random_state=42)
    y = np.array(ds_tr.targets)
    i150 = np.concatenate([tr_i[y[tr_i] == c][:150] for c in range(n_cls)])
    tr_ld, va_ld, te_ld = DataLoader(Subset(ds_tr, i150), 64, True), DataLoader(Subset(ds_ev, va_i), 64), DataLoader(ds_te, 64)

    # 1. Từ đầu
    m1 = SimpleCNN(3, n_cls, 3, 32, "gap", 0.25, 32)
    fit_model(m1, tr_ld, va_ld, epochs=15, lr=1e-3, pat=5, ckpt="m1.pt")
    print("Từ đầu      | params:", count_params(m1), "| test:", eval_loop(m1, te_ld, nn.CrossEntropyLoss())[1])

    # 2. Feature Extraction (đóng băng features của MobileNetV2)
    m2 = models.mobilenet_v2(weights="DEFAULT")
    for p in m2.features.parameters(): p.requires_grad = False
    m2.classifier[1] = nn.Linear(m2.last_channel, n_cls)
    fit_model(m2, tr_ld, va_ld, epochs=8, lr=1e-3, pat=4, ckpt="m2_fe.pt")
    print("Feature Ext | params:", count_params(m2), "| test:", eval_loop(m2, te_ld, nn.CrossEntropyLoss())[1])

    # 3. Fine-tuning giai đoạn 2 (mở khóa toàn bộ, lr nhỏ hơn 10 lần: 1e-4)
    for p in m2.parameters(): p.requires_grad = True
    fit_model(m2, tr_ld, va_ld, epochs=7, lr=1e-4, pat=4, ckpt="m2_ft.pt")
    print("Fine-tuning | params:", count_params(m2), "| test:", eval_loop(m2, te_ld, nn.CrossEntropyLoss())[1])

def cnn2_bai09_gradcam(model, img_tensor, target_layer=None):
    # Bài 9: Grad-CAM trên lớp Conv2d cuối cùng cho 1 ảnh shape (1, C, H, W)
    if target_layer is None:
        target_layer = [m for m in model.modules() if isinstance(m, nn.Conv2d)][-1]
    acts, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    model.to(DEVICE).eval()
    out = model(img_tensor.to(DEVICE))
    cls = int(out.argmax(1).item())
    model.zero_grad(); out[0, cls].backward()
    w = grads[0].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts[0]).sum(dim=1)).squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() + 1e-8)
    h1.remove(); h2.remove()
    return cam, cls

def cnn2_bai10(tr_ld, va_ld, te_ld, names):
    # Bài 10: Tổng hợp 200 ảnh/lớp + đánh giá CM + Grad-CAM
    set_seed(42)
    m = SimpleCNN(3, len(names), 3, 32, "gap", 0.25, 32)
    fit_model(m, tr_ld, va_ld, epochs=20, lr=1e-3, pat=5, ckpt="cnn2_b10.pt")
    cnn2_bai07(m, te_ld, names)
    xb, _ = next(iter(te_ld))
    cam, cls = cnn2_bai09_gradcam(m, xb[:1])
    plt.imshow(cam, cmap="jet"); plt.title(f"Grad-CAM pred={names[cls]}"); plt.show()

# ==================== PHẦN 3: RNN PHẦN 1 (10 BÀI TẬP) ====================
def rnn1_bai01(F=7, H=32):
    # Bài 1: Công thức & kiểm chứng số tham số 2 lớp hồi quy + Linear(H, 1)
    # PyTorch dùng 2 vector bias (b_ih, b_hh): lớp 1 = g*[H*(F+H)+2H], lớp 2 = g*[H*(H+H)+2H]
    for name, g in [("rnn", 1), ("gru", 3), ("lstm", 4)]:
        l1 = g * (H * (F + H) + 2 * H)
        l2 = g * (H * (H + H) + 2 * H)
        fc = H * 1 + 1
        m = TSModel(W=10, F=F, H=H, cell=name, n_layers=2, out_dim=1)
        print(f"{name.upper():4s} | Công thức={l1+l2+fc:,} (L1={l1:,}, L2={l2:,}, FC={fc}) | PyTorch={count_params(m):,}")

def rnn1_bai02_make_windows(series, window=48, horizon=1, target_col=0):
    # Bài 2: Cắt cửa sổ trượt bằng NumPy: M = N - window - horizon + 1
    M = len(series) - window - horizon + 1
    X = np.array([series[i:i+window] for i in range(M)], dtype="float32")
    Y = np.array([series[i+window:i+window+horizon, target_col] for i in range(M)], dtype="float32")
    return X, Y

def rnn1_bai03_baselines(y_series, test_start):
    # Bài 3: 5 baseline không cần học trên tập test -> MAE & RMSE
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

class ManualGRU(nn.Module):
    # Bài 4: Cài đặt GRU từ đầu đúng quy ước PyTorch (thứ tự cổng [r | z | n])
    def __init__(self, n_in, n_h):
        super().__init__(); self.n_h = n_h
        self.W_ih = nn.Parameter(torch.randn(3 * n_h, n_in) * 0.1)
        self.W_hh = nn.Parameter(torch.randn(3 * n_h, n_h) * 0.1)
        self.b_ih = nn.Parameter(torch.zeros(3 * n_h))
        self.b_hh = nn.Parameter(torch.zeros(3 * n_h))

    def forward(self, x):
        B, T, _ = x.shape
        h = x.new_zeros(B, self.n_h); hs = []
        for t in range(T):
            xr, xz, xn = (x[:, t] @ self.W_ih.T + self.b_ih).chunk(3, dim=1)
            hr, hz, hn = (h @ self.W_hh.T + self.b_hh).chunk(3, dim=1)
            r = torch.sigmoid(xr + hr)
            z = torch.sigmoid(xz + hz)
            n = torch.tanh(xn + r * hn)                 # Quy ước PyTorch
            h = (1.0 - z) * n + z * h
            hs.append(h)
        return torch.stack(hs, dim=1), h.unsqueeze(0)

def rnn1_bai04_check_gru():
    # Chép trọng số từ nn.GRU(4, 16) sang ManualGRU và kiểm chứng sai khác < 1e-5
    ref = nn.GRU(4, 16, batch_first=True)
    own = ManualGRU(4, 16)
    with torch.no_grad():
        own.W_ih.copy_(ref.weight_ih_l0); own.W_hh.copy_(ref.weight_hh_l0)
        own.b_ih.copy_(ref.bias_ih_l0);   own.b_hh.copy_(ref.bias_hh_l0)
    x = torch.randn(8, 30, 4)
    diff = (ref(x)[0] - own(x)[0]).abs().max().item()
    print(f"Sai khác lớn nhất ManualGRU vs nn.GRU: {diff:.2e}")
    return diff

def _ts_loader(X, Y, bs=128, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(Y)), batch_size=bs, shuffle=shuffle)

def rnn1_bai05_leakage(data_7feat, n_tr, n_va, W=48):
    # Bài 5: So sánh (a) không chuẩn hóa, (b) z-score train (ĐÚNG), (c) z-score toàn bộ (RÒ RỈ)
    modes = {
        "a_khong_chuan_hoa": (0.0, 1.0),
        "b_zscore_train":    (data_7feat[:n_tr].mean(0), data_7feat[:n_tr].std(0) + 1e-7),
        "c_zscore_toan_bo":  (data_7feat.mean(0),        data_7feat.std(0) + 1e-7),
    }
    for name, (mu, sd) in modes.items():
        set_seed(42); s = (data_7feat - mu) / sd
        Xtr, ytr = rnn1_bai02_make_windows(s[:n_tr], W, 1)
        Xva, yva = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 1)
        m = TSModel(W, s.shape[1], 64, "lstm")
        fit_model(m, _ts_loader(Xtr, ytr, 128, True), _ts_loader(Xva, yva, 128), epochs=15, lr=1e-3, pat=3, is_clf=False, ckpt="ts5.pt")
        _, _, yt, yp, _ = eval_loop(m, _ts_loader(Xva, yva, 128), nn.MSELoss(), is_clf=False)
        sd0 = sd[0] if np.ndim(sd) else sd
        print(f"{name:18s} | Val MAE (kW) = {mean_absolute_error(yt*sd0, yp*sd0):.4f}")

def rnn1_bai06_clipping(Xtr, ytr, Xva, yva):
    # Bài 6: Bùng nổ gradient trên nn.RNN (W=96, H=64, SGD momentum 0.9, 8 epoch)
    tr_ld, va_ld = _ts_loader(Xtr, ytr, 128, True), _ts_loader(Xva, yva, 128)
    for tag, lr, clip in [("no_clip_0.05", 0.05, None), ("clip1_0.05", 0.05, 1.0), ("clip1_0.01", 0.01, 1.0)]:
        set_seed(42)
        m = TSModel(Xtr.shape[1], Xtr.shape[2], 64, "rnn")
        h = fit_model(m, tr_ld, va_ld, epochs=8, lr=lr, pat=8, opt_name="momentum", clip=clip, is_clf=False, ckpt=None)
        print(f"[{tag}] final_val_mse={h['va_loss'][-1]:.4f} | max_gnorm={max(h['gmax']):.2e}")
        plt.semilogy(h["gmax"], label=tag)
    plt.legend(); plt.title("Max Gradient Norm (log)"); plt.show()

def rnn1_bai07_multiseed(Xtr, ytr, Xva, yva, Xte, yte):
    # Bài 7: Chạy lặp 3 seed (0, 1, 2) cho MLP và LSTM -> báo cáo mean ± std (ddof=1)
    for cell in ["mlp", "lstm"]:
        va_m, te_m = [], []
        for s in [0, 1, 2]:
            set_seed(s)                                 # Đặt seed TRƯỚC khi tạo DataLoader
            tr_ld, va_ld, te_ld = _ts_loader(Xtr, ytr, 128, True), _ts_loader(Xva, yva, 128), _ts_loader(Xte, yte, 128)
            m = TSModel(Xtr.shape[1], Xtr.shape[2], 64, cell)
            fit_model(m, tr_ld, va_ld, epochs=15, lr=1e-3, pat=3, is_clf=False, ckpt="ts7.pt")
            va_m.append(eval_loop(m, va_ld, nn.MSELoss(), False)[1])
            te_m.append(eval_loop(m, te_ld, nn.MSELoss(), False)[1])
        print(f"{cell.upper():4s} | Val MAE={np.mean(va_m):.4f}±{np.std(va_m, ddof=1):.4f} | Test MAE={np.mean(te_m):.4f}±{np.std(te_m, ddof=1):.4f}")

def rnn1_bai08_24h(series_1d, n_tr, n_va, W=72):
    # Bài 8: Dự báo 24 giờ - Trực tiếp (out_dim=24) vs Đệ quy (lặp 1 bước 24 lần)
    s = series_1d.reshape(-1, 1)
    Xtr24, ytr24 = rnn1_bai02_make_windows(s[:n_tr], W, 24)
    Xva24, yva24 = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 24)
    Xte24, yte24 = rnn1_bai02_make_windows(s[n_va-W:], W, 24)
    m_dir = TSModel(W, 1, 64, "lstm", out_dim=24)
    fit_model(m_dir, _ts_loader(Xtr24, ytr24, 128, True), _ts_loader(Xva24, yva24, 128), epochs=10, is_clf=False, ckpt="dir.pt")
    with torch.no_grad():
        pred_dir = m_dir.eval()(torch.tensor(Xte24[::24]).to(DEVICE)).cpu().numpy()

    Xtr1, ytr1 = rnn1_bai02_make_windows(s[:n_tr], W, 1)
    Xva1, yva1 = rnn1_bai02_make_windows(s[n_tr-W:n_va], W, 1)
    m_rec = TSModel(W, 1, 64, "lstm", out_dim=1)
    fit_model(m_rec, _ts_loader(Xtr1, ytr1, 128, True), _ts_loader(Xva1, yva1, 128), epochs=10, is_clf=False, ckpt="rec.pt")
    win = torch.tensor(Xte24[::24]).to(DEVICE); preds = []
    with torch.no_grad():
        m_rec.eval()
        for _ in range(24):
            p = m_rec(win); preds.append(p.cpu().numpy())
            win = torch.cat([win[:, 1:, :], p[:, None, :]], dim=1)
    pred_rec = np.concatenate(preds, axis=1)
    y_true = yte24[::24]
    plt.plot(np.abs(pred_dir - y_true).mean(0), label="Trực tiếp")
    plt.plot(np.abs(pred_rec - y_true).mean(0), label="Đệ quy")
    plt.xlabel("Tầm dự báo h"); plt.ylabel("MAE"); plt.legend(); plt.show()

def rnn1_bai09_temperature(csv_path="../data/daily_min_temperatures.csv", W=14):
    # Bài 9: Quy trình chuẩn cho chuỗi nhiệt độ Melbourne (70/15/15 + sin/cos mùa + Ridge/MLP/LSTM/GRU)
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
    ridge = Ridge().fit(Xtr.reshape(len(Xtr), -1), ytr.ravel())
    p_r = ridge.predict(Xte.reshape(len(Xte), -1)) * sd[0] + mu[0]
    print(f"Ridge | Test MAE = {mean_absolute_error(yte.ravel()*sd[0]+mu[0], p_r):.4f}")
    for cell in ["mlp", "lstm", "gru"]:
        set_seed(42)
        m = TSModel(W, s.shape[1], 32, cell)
        fit_model(m, _ts_loader(Xtr, ytr, 64, True), _ts_loader(Xva, yva, 64), epochs=20, pat=5, is_clf=False, ckpt=f"t_{cell}.pt")
        _, _, yt, yp, _ = eval_loop(m, _ts_loader(Xte, yte, 64), nn.MSELoss(), False)
        print(f"{cell.upper():5s} | Test MAE = {mean_absolute_error(yt*sd[0]+mu[0], yp*sd[0]+mu[0]):.4f}")

class Seq2SeqForecaster(nn.Module):
    # Bài 10: Encoder nn.LSTM + Decoder nn.LSTMCell với teacher forcing p=0.5 khi train
    def __init__(self, H=64, horizon=24):
        super().__init__(); self.horizon = horizon
        self.enc = nn.LSTM(1, H, batch_first=True)
        self.dec = nn.LSTMCell(1, H)
        self.fc = nn.Linear(H, 1)

    def forward(self, x, y_true=None, tf_prob=0.0):
        _, (h, c) = self.enc(x)                         # h, c: (1, B, H)
        h, c = h.squeeze(0), c.squeeze(0)
        inp = x[:, -1, :1]; outs = []
        for t in range(self.horizon):
            h, c = self.dec(inp, (h, c))
            pred = self.fc(h); outs.append(pred)
            use_true = (y_true is not None) and (random.random() < tf_prob)
            inp = y_true[:, t:t+1] if use_true else pred
        return torch.cat(outs, dim=1)                   # (B, 24)

def train_seq2seq(model, tr_ld, epochs=10, lr=1e-3, tf_prob=0.5):
    # Vòng lặp huấn luyện riêng cho Seq2Seq có truyền y_true (teacher forcing) + clip_grad_norm_
    model.to(DEVICE).train()
    opt, crit = torch.optim.Adam(model.parameters(), lr=lr), nn.MSELoss()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(xb, yb, tf_prob=tf_prob), yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item() * yb.size(0); n += yb.size(0)
        print(f"Seq2Seq Ep {ep} | MSE={tot/n:.4f}")

# ==================== PHẦN 4: RNN PHẦN 2 (10 BÀI TẬP) ====================
def tok_vn(s):
    return re.findall(r"[\w_]+", str(s).lower())

def build_vocab(texts, min_freq=2):
    cnt = Counter(w for s in texts for w in tok_vn(s))
    itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= min_freq]
    return itos, {w: i for i, w in enumerate(itos)}

class TextDS(Dataset):
    def __init__(self, texts, labels, stoi, max_len=200, trunc="head"):
        self.x = []
        for s in texts:
            toks = tok_vn(s)
            toks = toks[:max_len] if trunc == "head" else toks[-max_len:]
            self.x.append([stoi.get(w, 1) for w in toks] or [1])
        self.y = list(labels)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]

def collate_text(batch):
    # Đệm bằng 0 về độ dài lớn nhất trong batch, trả về (x, lengths, y)
    lens = torch.tensor([len(s) for s, _ in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lens.max()), dtype=torch.long)
    for i, (s, _) in enumerate(batch): x[i, :len(s)] = torch.tensor(s)
    y = torch.tensor([lab for _, lab in batch], dtype=torch.long)
    return x, lens, y

class BucketBatchSampler:
    # Gom lô theo độ dài (RNN Phần 2): giảm tỉ lệ <pad> từ ~61% xuống ~2.6%
    def __init__(self, ds, bs=64, shuffle=True):
        self.lens = [len(s) for s in ds.x]; self.bs = bs; self.shuffle = shuffle
    def __iter__(self):
        idx = list(range(len(self.lens)))
        if self.shuffle: random.shuffle(idx)
        batches = []
        for i in range(0, len(idx), self.bs * 50):
            chunk = sorted(idx[i:i + self.bs * 50], key=lambda k: self.lens[k])
            batches += [chunk[j:j + self.bs] for j in range(0, len(chunk), self.bs)]
        if self.shuffle: random.shuffle(batches)
        return iter(batches)
    def __len__(self): return (len(self.lens) + self.bs - 1) // self.bs

def load_reviews_csv(base_dir="../data/reviews"):
    return (pd.read_csv(f"{base_dir}/train.csv"),
            pd.read_csv(f"{base_dir}/val.csv"),
            pd.read_csv(f"{base_dir}/test.csv"))

def rnn2_bai01_stats(dtr):
    # Bài 1: Thống kê từng lớp (số câu, mean, median, >200, top-15 từ, % câu & token mất khi cắt 200)
    stops = {"và", "là", "có", "của", "rất", "quán", "mình", "ăn", "cũng", "nhưng", "thì", "được", "không"}
    for lab in [0, 1]:
        toks = [tok_vn(s) for s in dtr[dtr["label"] == lab]["text"]]
        lens = np.array([len(t) for t in toks])
        top15 = Counter(w for t in toks for w in t if w not in stops).most_common(15)
        print(f"Lớp {lab}: n={len(lens)} mean={lens.mean():.1f} med={np.median(lens):.0f} >200={(lens>200).mean()*100:.1f}%")
        print("  Top-15:", [w for w, _ in top15])
    all_l = np.array([len(tok_vn(s)) for s in dtr["text"]])
    print(f"Cắt 200: mất {(all_l>200).mean()*100:.2f}% câu | mất {np.maximum(all_l-200,0).sum()/all_l.sum()*100:.2f}% token")

def rnn2_bai02_vocab_oov(dtr, dte, E=128):
    # Bài 2: |V|, OOV theo token & type trên test, tham số & dung lượng MB của Embedding
    cnt_tr = Counter(w for s in dtr["text"] for w in tok_vn(s))
    te_toks = [w for s in dte["text"] for w in tok_vn(s)]; te_types = set(te_toks)
    for mf in [1, 2, 5]:
        V_set = {w for w, c in cnt_tr.items() if c >= mf}; V = len(V_set) + 2
        oov_tok = sum(w not in V_set for w in te_toks) / len(te_toks)
        oov_type = sum(w not in V_set for w in te_types) / len(te_types)
        print(f"mf={mf} | |V|={V:6,} | OOV_tok={oov_tok*100:.2f}% | OOV_type={oov_type*100:.2f}% | Emb={V*E:,} ({V*E*4/1024**2:.2f} MB)")

def rnn2_bai03_count_params(V=13476, E=128, H=64):
    # Bài 3: Kiểm chứng số tham số từng khối của TextRNN gốc (BiLSTM + Attention)
    m = TextRNN(V, 2, E=E, H=H, cell="lstm", bi=True, pool="attn")
    for n, mod in [("Embedding", m.emb), ("BiLSTM", m.rnn), ("Attention", m.att), ("Linear", m.fc)]:
        print(f"{n:10s}: {count_params(mod):>10,}")
    tot = count_params(m)
    print(f"TỔNG: {tot:,} | Embedding chiếm {count_params(m.emb)/tot*100:.1f}%")

def rnn2_bai04_maxlen(dtr, dva):
    # Bài 4: Quét max_len {32, 64, 128, 256} -> val acc & giây/epoch
    _, stoi = build_vocab(dtr["text"], min_freq=2)
    accs = []
    for ml in [32, 64, 128, 256]:
        set_seed(42); t0 = time.time()
        tr_ds, va_ds = TextDS(dtr["text"], dtr["label"], stoi, ml), TextDS(dva["text"], dva["label"], stoi, ml)
        tr_ld = DataLoader(tr_ds, batch_sampler=BucketBatchSampler(tr_ds, 64, True), collate_fn=collate_text)
        va_ld = DataLoader(va_ds, batch_sampler=BucketBatchSampler(va_ds, 64, False), collate_fn=collate_text)
        h = fit_model(TextRNN(len(stoi), 2), tr_ld, va_ld, epochs=4, lr=2e-3, clip=1.0, ckpt=None)
        accs.append(max(h["va_acc"]))
        print(f"max_len={ml:3d} | val_acc={accs[-1]:.4f} | {(time.time()-t0)/len(h['tr_loss']):.1f}s/ep")
    plt.plot([32, 64, 128, 256], accs, "o-"); plt.xlabel("max_len"); plt.ylabel("Val Acc"); plt.show()

def rnn2_bai05_padding_pack_bucket(dtr, dva):
    # Bài 5: LSTM 1 chiều pool='last' (6 epoch): (a) random no-pack, (b) random + pack, (c) bucket no-pack
    _, stoi = build_vocab(dtr["text"], min_freq=2)
    tr_ds, va_ds = TextDS(dtr["text"], dtr["label"], stoi, 200), TextDS(dva["text"], dva["label"], stoi, 200)
    cfgs = [("a_rand_nopack", False, False), ("b_rand_pack", False, True), ("c_bucket_nopack", True, False)]
    for name, bucket, pack in cfgs:
        set_seed(42); t0 = time.time()
        if bucket:
            tr_ld = DataLoader(tr_ds, batch_sampler=BucketBatchSampler(tr_ds, 64, True), collate_fn=collate_text)
            va_ld = DataLoader(va_ds, batch_sampler=BucketBatchSampler(va_ds, 64, False), collate_fn=collate_text)
        else:
            tr_ld = DataLoader(tr_ds, 64, shuffle=True, collate_fn=collate_text)
            va_ld = DataLoader(va_ds, 64, shuffle=False, collate_fn=collate_text)
        m = TextRNN(len(stoi), 2, cell="lstm", bi=False, pool="last", pack=pack)
        h = fit_model(m, tr_ld, va_ld, epochs=6, lr=2e-3, pat=6, clip=1.0, ckpt=None)
        print(f"{name:16s} | ep1={h['va_acc'][0]:.4f} | best={max(h['va_acc']):.4f} | {(time.time()-t0)/6:.1f}s/ep")

def rnn2_bai06_truncate(dtr, dva):
    # Bài 6: max_len=48, so sánh giữ 48 token đầu (head) vs 48 token cuối (tail)
    _, stoi = build_vocab(dtr["text"], min_freq=2)
    for mode in ["head", "tail"]:
        set_seed(42)
        tr_ds, va_ds = TextDS(dtr["text"], dtr["label"], stoi, 48, mode), TextDS(dva["text"], dva["label"], stoi, 48, mode)
        tr_ld = DataLoader(tr_ds, batch_sampler=BucketBatchSampler(tr_ds, 64, True), collate_fn=collate_text)
        va_ld = DataLoader(va_ds, batch_sampler=BucketBatchSampler(va_ds, 64, False), collate_fn=collate_text)
        h = fit_model(TextRNN(len(stoi), 2), tr_ld, va_ld, epochs=5, lr=2e-3, clip=1.0, ckpt=None)
        print(f"trunc={mode:4s} | best_val_acc={max(h['va_acc']):.4f}")

def rnn2_bai07_threshold(model, va_ld, te_ld, target_recall=0.95):
    # Bài 7: Chọn ngưỡng theta lớn nhất trên val để Recall lớp tiêu cực (0) >= 0.95 + PR curve
    _, _, yva, _, pva = eval_loop(model, va_ld, nn.CrossEntropyLoss())
    p_va_neg, yva_neg = pva[:, 0], (yva == 0).astype(int)
    best_th = 0.01
    for th in np.linspace(0.01, 0.99, 99):
        pred = (p_va_neg >= th).astype(int)
        if (pred & yva_neg).sum() / max(yva_neg.sum(), 1) >= target_recall: best_th = th
    _, _, yte, _, pte = eval_loop(model, te_ld, nn.CrossEntropyLoss())
    p_te_neg, yte_neg = pte[:, 0], (yte == 0).astype(int)
    for th in [0.5, best_th]:
        pred = (p_te_neg >= th).astype(int); tp = (pred & yte_neg).sum()
        print(f"theta={th:.2f} | P={tp/max(pred.sum(),1):.4f} | R={tp/yte_neg.sum():.4f} | Gắn cờ={pred.mean()*100:.1f}%")
    pr, rc, _ = precision_recall_curve(yte_neg, p_te_neg)
    plt.plot(rc, pr); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR Curve"); plt.show()

@torch.no_grad()
def predict_texts(model, stoi, texts, max_len=200):
    model.to(DEVICE).eval()
    seqs = [[stoi.get(w, 1) for w in tok_vn(s)[:max_len]] or [1] for s in texts]
    lens = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    x = torch.zeros(len(seqs), int(lens.max()), dtype=torch.long)
    for i, s in enumerate(seqs): x[i, :len(s)] = torch.tensor(s)
    logits, w = model(x.to(DEVICE), lens.to(DEVICE), return_attn=True)
    return F.softmax(logits, dim=1).cpu().numpy(), w.cpu().numpy()

def rnn2_bai08_checklist(model, stoi):
    # Bài 8: Kiểm thử hành vi CheckList (MFT, DIR, INV) trên câu tách từ tiếng Việt
    mft = [("đồ_ăn rất ngon phục_vụ nhiệt_tình", 1), ("chẳng có gì để chê", 1),
           ("không phải là không ngon", 1), ("món ăn ngon nhưng nhân_viên quá tệ", 0)]
    ps, _ = predict_texts(model, stoi, [t for t, _ in mft])
    print("MFT:", [(t, f"P(+)={p[1]:.3f}", "OK" if (p[1]>=0.5)==y else "FAIL") for (t, y), p in zip(mft, ps)])
    p_dir, _ = predict_texts(model, stoi, ["đồ_ăn ngon", "đồ_ăn không ngon"])
    print(f"DIR: {p_dir[0,1]:.3f} -> {p_dir[1,1]:.3f} | {'OK' if p_dir[0,1]-p_dir[1,1]>=0.05 else 'FAIL'}")
    p_inv, _ = predict_texts(model, stoi, ["quán phở rất ngon", "quán bún rất ngon"])
    print(f"INV: {p_inv[0,1]:.3f} vs {p_inv[1,1]:.3f} | {'OK' if (p_inv[0,1]>=0.5)==(p_inv[1,1]>=0.5) else 'FAIL'}")

@torch.no_grad()
def rnn2_bai09_attn_vs_occlusion(model, stoi, texts_100):
    # Bài 9: So sánh Attention vs Occlusion trên 100 câu (Spearman + xóa top-3 từ)
    model.to(DEVICE).eval()
    sp_l, d_att, d_occ, d_rnd = [], [], [], []
    for s in texts_100:
        ids = [stoi.get(w, 1) for w in tok_vn(s)[:60]]
        L = len(ids)
        if L < 5: continue
        x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
        l = torch.tensor([L], dtype=torch.long, device=DEVICE)
        logits, w = model(x, l, return_attn=True)
        pr = F.softmax(logits, dim=1)[0]; cls = int(pr.argmax()); p0 = float(pr[cls])
        att_w = w[0, :L].cpu().numpy()
        # Occlusion: thay từng vị trí bằng <unk>=1
        X_occ = x.repeat(L, 1); X_occ[torch.arange(L), torch.arange(L)] = 1
        occ_p = F.softmax(model(X_occ, l.repeat(L)), dim=1)[:, cls].cpu().numpy()
        occ_w = p0 - occ_p
        r = spearmanr(att_w, occ_w).statistic
        if not np.isnan(r): sp_l.append(r)
        for idxs, bag in [(np.argsort(-att_w)[:3], d_att), (np.argsort(-occ_w)[:3], d_occ),
                          (np.random.choice(L, 3, replace=False), d_rnd)]:
            x2 = x.clone(); x2[0, idxs] = 1
            bag.append(p0 - float(F.softmax(model(x2, l), dim=1)[0, cls]))
    print(f"Spearman={np.mean(sp_l):.3f} | Drop top-3: Attn={np.mean(d_att):.3f}, Occ={np.mean(d_occ):.3f}, Rnd={np.mean(d_rnd):.3f}")

def rnn2_bai10_language_model(dtr, dva, seq_len=35, bs=32, epochs=4):
    # Bài 10: Language Model LSTM 2 lớp (E=128, H=256), truncated BPTT (.detach()), Perplexity & sinh câu
    pos_tr, pos_va = dtr[dtr["label"] == 1]["text"], dva[dva["label"] == 1]["text"]
    cnt = Counter(w for s in pos_tr for w in tok_vn(s))
    itos = ["<pad>", "<unk>", "<eos>"] + [w for w, c in cnt.items() if c >= 2]
    stoi = {w: i for i, w in enumerate(itos)}; V = len(itos)

    def batchify(texts):
        ids = [stoi.get(w, 1) for s in texts for w in (tok_vn(s) + ["<eos>"])]
        nb = len(ids) // bs
        return torch.tensor(ids[:nb * bs], dtype=torch.long).view(bs, nb)

    tr_mat, va_mat = batchify(pos_tr).to(DEVICE), batchify(pos_va).to(DEVICE)
    class LSTMLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, 128)
            self.rnn = nn.LSTM(128, 256, num_layers=2, batch_first=True)
            self.fc = nn.Linear(256, V)
        def forward(self, x, st=None):
            o, st = self.rnn(self.emb(x), st)
            return self.fc(o), st

    lm = LSTMLM().to(DEVICE); opt = torch.optim.Adam(lm.parameters(), lr=2e-3); crit = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        lm.train(); st = None
        for i in range(0, tr_mat.size(1) - seq_len - 1, seq_len):
            xb, yb = tr_mat[:, i:i+seq_len], tr_mat[:, i+1:i+seq_len+1]
            if st is not None: st = (st[0].detach(), st[1].detach())  # Truncated BPTT
            opt.zero_grad(); logits, st = lm(xb, st)
            loss = crit(logits.reshape(-1, V), yb.reshape(-1))
            loss.backward(); nn.utils.clip_grad_norm_(lm.parameters(), 1.0); opt.step()
        # Tính Perplexity trên val
        lm.eval(); st, vloss, vn = None, 0.0, 0
        with torch.no_grad():
            for i in range(0, va_mat.size(1) - seq_len - 1, seq_len):
                xb, yb = va_mat[:, i:i+seq_len], va_mat[:, i+1:i+seq_len+1]
                logits, st = lm(xb, st)
                vloss += crit(logits.reshape(-1, V), yb.reshape(-1)).item(); vn += 1
        print(f"Ep {ep} | Val Perplexity = {np.exp(vloss/max(vn,1)):.1f} (Đoán đều = {V})")

    # Sinh câu từ "quán này" với nhiệt độ T = 0.5 / 1.0 / 1.5
    lm.eval()
    with torch.no_grad():
        for T in [0.5, 1.0, 1.5]:
            ids = [stoi.get(w, 1) for w in tok_vn("quán này")]
            for _ in range(15):
                logits, _ = lm(torch.tensor([ids[-seq_len:]], device=DEVICE))
                probs = F.softmax(logits[0, -1] / T, dim=-1)
                nxt = int(torch.multinomial(probs, 1).item())
                ids.append(nxt)
                if nxt == 2: break
            print(f"T={T}:", " ".join(itos[i] for i in ids))

if __name__ == "__main__":
    set_seed(42)
    # --- Ví dụ chạy nhanh kiểm chứng không cần tải dữ liệu ---
    cnn1_bai04()               # Quét 12 cấu hình CNN <= 300k params
    rnn1_bai01()               # Công thức vs PyTorch số tham số 2 lớp RNN/GRU/LSTM
    rnn1_bai04_check_gru()     # Kiểm chứng ManualGRU vs nn.GRU (< 1e-5)
    rnn2_bai03_count_params()  # Kiểm chứng tham số BiLSTM + Attention
