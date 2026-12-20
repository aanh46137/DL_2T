# ==============================================================================
# KHUNG CODE CHUẨN ÔN THI TX2 - DEEP LEARNING (CNN ẢNH & RNN VĂN BẢN)
# Thiết kế: Ngắn gọn - Dễ thuộc - Dùng chung 1 khung Train/Eval/Report cho cả 2
# ==============================================================================

import os, random, re
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
)

# ==============================================================================
# BƯỚC 1: CỐ ĐỊNH SEED, THIẾT BỊ & HÀM TIỆN ÍCH (DÙNG CHUNG - HỌC THUỘC)
# ==============================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# BƯỚC 2: KHUNG TRAIN / EVAL / FIT DÙNG CHUNG CHO CẢ CNN VÀ RNN (HỌC THUỘC)
# Mẹo: Tự nhận diện batch 2 phần tử (CNN: x, y) hay 3 phần tử (RNN: x, lengths, y)
# ==============================================================================
def forward_batch(model, batch, device):
    if len(batch) == 2:  # CNN: (x, y)
        x, y = batch[0].to(device), batch[1].to(device)
        return model(x), y
    else:                # RNN: (x, lengths, y)
        x, lengths, y = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        return model(x, lengths), y

def train_one_epoch(model, loader, criterion, optimizer, device, clip=None):
    model.train()                               # Bật Dropout, BatchNorm
    total_loss, correct, n = 0.0, 0, 0
    for batch in loader:
        optimizer.zero_grad()                   # 1. Xóa gradient cũ
        out, y = forward_batch(model, batch, device)  # 2. Lan truyền xuôi
        loss = criterion(out, y)                # 3. Tính loss
        loss.backward()                         # 4. Lan truyền ngược
        if clip:                                # (RNN) Cắt gradient chống bùng nổ
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()                        # 5. Cập nhật trọng số

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (out.argmax(1) == y).sum().item()
        n += bs
    return total_loss / n, correct / n

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()                                # Tắt Dropout, cố định BatchNorm
    total_loss, n = 0.0, 0
    y_true, y_pred, y_prob = [], [], []
    for batch in loader:
        out, y = forward_batch(model, batch, device)
        loss = criterion(out, y)
        probs = F.softmax(out, dim=1)

        bs = y.size(0)
        total_loss += loss.item() * bs
        n += bs
        y_true.extend(y.cpu().numpy())
        y_pred.extend(out.argmax(1).cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

    y_true, y_pred, y_prob = np.array(y_true), np.array(y_pred), np.array(y_prob)
    acc = (y_true == y_pred).mean()
    return total_loss / n, acc, y_true, y_pred, y_prob

def fit(model, train_loader, val_loader, epochs=15, lr=1e-3,
        patience=4, ckpt="best.pt", clip=None, weight_decay=0.0):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss, wait = float("inf"), 0
    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}

    for ep in range(1, epochs + 1):
        tr_l, tr_a = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE, clip)
        va_l, va_a, _, _, _ = evaluate(model, val_loader, criterion, DEVICE)

        hist["tr_loss"].append(tr_l); hist["tr_acc"].append(tr_a)
        hist["va_loss"].append(va_l); hist["va_acc"].append(va_a)

        mark = ""
        if va_l < best_loss - 1e-5:
            best_loss, wait = va_l, 0
            torch.save(model.state_dict(), ckpt)
            mark = "*"
        else:
            wait += 1

        print(f"Ep {ep:02d}/{epochs} | tr_loss {tr_l:.4f} acc {tr_a:.4f} | va_loss {va_l:.4f} acc {va_a:.4f} {mark}")
        if wait >= patience:
            print(f"-> Early stopping tại epoch {ep}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))  # Nạp lại trọng số tốt nhất
    return hist


# ==============================================================================
# BƯỚC 3: ĐÁNH GIÁ & VẼ BIỂU ĐỒ DÙNG CHUNG (HỌC THUỘC)
# ==============================================================================
def plot_history(hist, title="Learning Curve"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["tr_loss"], "--", label="train")
    ax[0].plot(hist["va_loss"], label="val")
    ax[0].set_title(f"{title} - Loss"); ax[0].legend()

    ax[1].plot(hist["tr_acc"], "--", label="train")
    ax[1].plot(hist["va_acc"], label="val")
    ax[1].set_title(f"{title} - Accuracy"); ax[1].legend()
    plt.tight_layout(); plt.show()

def eval_report(model, test_loader, class_names=None):
    criterion = nn.CrossEntropyLoss()
    loss, acc, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, DEVICE)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"TEST Loss: {loss:.4f} | Acc: {acc*100:.2f}% | Macro-F1: {f1:.4f}")
    if y_prob.shape[1] == 2:
        print(f"ROC-AUC: {roc_auc_score(y_true, y_prob[:, 1]):.4f}")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", xticks_rotation=45)
    plt.title("Confusion Matrix"); plt.tight_layout(); plt.show()

    # Top-k mẫu sai tự tin nhất (Worst Errors)
    wrong = np.where(y_pred != y_true)[0]
    conf = y_prob[wrong].max(axis=1)
    worst_idx = wrong[np.argsort(-conf)]
    return y_true, y_pred, y_prob, worst_idx


# ==============================================================================
# NHÁNH A: MÔ HÌNH CNN CHO BÀI TOÁN ẢNH (ImageFolder & Ảnh xám .npz)
# ==============================================================================
def get_image_loaders(data_dir, img_size=32, batch_size=64, val_ratio=0.2, augment=True, seed=42):
    """Dùng cho dữ liệu dạng thư mục: data_dir/train/<class>/..., data_dir/test/<class>/..."""
    tf_eval = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # Hoặc thay MEAN, STD của tập train
    ])
    if augment:
        tf_train = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(img_size, padding=4),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    else:
        tf_train = tf_eval

    full_tr = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=tf_train)
    full_va = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=tf_eval)
    test_ds = datasets.ImageFolder(os.path.join(data_dir, "test"),  transform=tf_eval)

    # Chia train / val phân tầng (stratified)
    idx = np.arange(len(full_tr))
    tr_idx, va_idx = train_test_split(idx, test_size=val_ratio, stratify=full_tr.targets, random_state=seed)

    tr_loader = DataLoader(Subset(full_tr, tr_idx), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(Subset(full_va, va_idx), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(test_ds,                 batch_size=batch_size, shuffle=False)
    return tr_loader, va_loader, te_loader, full_tr.classes

class SimpleCNN(nn.Module):
    """CNN chuẩn 2-3 khối Conv-BN-ReLU-MaxPool -> AdaptiveAvgPool (GAP) -> Linear.
    Ưu điểm: Dùng AdaptiveAvgPool2d(1) nên KHÔNG cần tính tay kích thước Flatten!"""
    def __init__(self, in_ch=3, num_classes=4, base=32, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            # Khối 1
            nn.Conv2d(in_ch, base, 3, padding=1), nn.BatchNorm2d(base), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout * 0.5),
            # Khối 2
            nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.ReLU(),
            nn.MaxPool2d(2), nn.Dropout2d(dropout * 0.5),
            # Khối 3
            nn.Conv2d(base * 2, base * 4, 3, padding=1), nn.BatchNorm2d(base * 4), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base * 4, num_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))

def build_transfer_cnn(num_classes=4, freeze_backbone=True):
    """Transfer Learning gọn (MobileNetV2). Đổi freeze_backbone=False khi Fine-tuning."""
    m = models.mobilenet_v2(weights="DEFAULT")
    if freeze_backbone:
        for p in m.features.parameters():
            p.requires_grad = False
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    return m

def grad_cam(model, img_tensor, target_layer, class_idx=None):
    """Grad-CAM siêu ngắn (15 dòng) cho 1 ảnh tensor shape (1, C, H, W)."""
    acts, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))

    model.eval()
    out = model(img_tensor.to(DEVICE))
    if class_idx is None:
        class_idx = out.argmax(1).item()
    model.zero_grad()
    out[0, class_idx].backward()

    w = grads[0].mean(dim=(2, 3), keepdim=True)     # Trọng số trung bình mỗi kênh
    cam = F.relu((w * acts[0]).sum(dim=1)).squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() + 1e-8)    # Chuẩn hóa [0, 1]
    h1.remove(); h2.remove()
    return cam, class_idx


# ==============================================================================
# NHÁNH B: MÔ HÌNH RNN / LSTM / GRU CHO BÀI TOÁN VĂN BẢN (TEXT)
# ==============================================================================
def tokenize(text):
    return re.findall(r"[\w_]+", str(text).lower())

class Vocab:
    def __init__(self, texts, min_freq=2):
        cnt = Counter(tok for t in texts for tok in tokenize(t))
        self.itos = ["<pad>", "<unk>"] + [w for w, c in cnt.items() if c >= min_freq]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len=200):
        ids = [self.stoi.get(w, 1) for w in tokenize(text)[:max_len]]
        return ids if ids else [1]

class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=200):
        self.x = [vocab.encode(t, max_len) for t in texts]
        self.y = list(labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]

def collate_text(batch):
    """Đệm (padding) bằng 0 về độ dài lớn nhất trong batch, trả về (x, lengths, y)."""
    lengths = torch.tensor([len(s) for s, _ in batch], dtype=torch.long)
    x = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for i, (s, _) in enumerate(batch):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    y = torch.tensor([lab for _, lab in batch], dtype=torch.long)
    return x, lengths, y

def get_text_loaders(train_csv, val_csv, test_csv, text_col="text", label_col="label",
                     min_freq=2, max_len=200, batch_size=64):
    df_tr, df_va, df_te = pd.read_csv(train_csv), pd.read_csv(val_csv), pd.read_csv(test_csv)
    vocab = Vocab(df_tr[text_col], min_freq=min_freq)

    tr_ds = TextDataset(df_tr[text_col], df_tr[label_col], vocab, max_len)
    va_ds = TextDataset(df_va[text_col], df_va[label_col], vocab, max_len)
    te_ds = TextDataset(df_te[text_col], df_te[label_col], vocab, max_len)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,  collate_fn=collate_text)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_text)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_text)
    return tr_loader, va_loader, te_loader, vocab

class TextRNN(nn.Module):
    """Embedding -> RNN/LSTM/GRU (1 hoặc 2 chiều) -> Mask Pooling (last/mean/attn) -> Linear."""
    def __init__(self, vocab_size, num_classes=2, emb_dim=128, hidden=64,
                 cell="lstm", bi=True, pool="attn", dropout=0.3):
        super().__init__()
        self.pool = pool
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True, bidirectional=bi)

        out_dim = hidden * (2 if bi else 1)
        self.att = nn.Sequential(nn.Linear(out_dim, out_dim), nn.Tanh(), nn.Linear(out_dim, 1, bias=False))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x, lengths, return_attn=False):
        B, T = x.shape
        out, _ = self.rnn(self.drop(self.emb(x)))                      # (B, T, D)
        mask = torch.arange(T, device=x.device)[None, :] < lengths[:, None]  # (B, T) True=token thật

        w = None
        if self.pool == "last":
            idx = (lengths - 1).clamp(min=0)
            z = out[torch.arange(B, device=x.device), idx]             # Lấy đúng vị trí token cuối thật
        elif self.pool == "mean":
            z = (out * mask[..., None]).sum(1) / lengths[:, None].clamp(min=1)
        else:  # "attn" (mặc định)
            scores = self.att(out).squeeze(-1).masked_fill(~mask, -1e4)
            w = F.softmax(scores, dim=1)                               # (B, T)
            z = (out * w[..., None]).sum(1)

        logits = self.fc(self.drop(z))
        return (logits, w) if return_attn else logits

@torch.no_grad()
def predict_text(model, vocab, text, max_len=200):
    """Dự đoán 1 câu tự viết + in trọng số Attention của từng từ."""
    model.eval()
    tokens = tokenize(text)[:max_len]
    ids = torch.tensor([vocab.encode(text, max_len)], dtype=torch.long, device=DEVICE)
    lengths = torch.tensor([ids.size(1)], dtype=torch.long, device=DEVICE)
    logits, w = model(ids, lengths, return_attn=True)
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    attn = w[0].cpu().numpy() if w is not None else None
    return probs, tokens, attn


# ==============================================================================
# DEMO CHẠY THỬ NHANH (BẰNG DỮ LIỆU GIẢ LẬP - KHI THI CHỈ THAY LOADER THẬT)
# ==============================================================================
if __name__ == "__main__":
    set_seed(42)
    print(f"Device: {DEVICE}")

    # --- 1. DEMO CNN (Ảnh 3x32x32, 4 lớp) ---
    print("\n=== DEMO CNN (ẢNH) ===")
    X_img = torch.randn(64, 3, 32, 32)
    y_img = torch.randint(0, 4, (64,))
    img_ds = torch.utils.data.TensorDataset(X_img, y_img)
    tr_img = DataLoader(img_ds, batch_size=16, shuffle=True)
    va_img = DataLoader(img_ds, batch_size=16, shuffle=False)

    cnn = SimpleCNN(in_ch=3, num_classes=4, base=16).to(DEVICE)
    print(f"CNN params: {count_params(cnn):,}")
    fit(cnn, tr_img, va_img, epochs=2, lr=1e-3, ckpt="demo_cnn.pt")

    # --- 2. DEMO RNN (Văn bản tiếng Việt, 2 lớp) ---
    print("\n=== DEMO RNN (VĂN BẢN) ===")
    sample_texts = [
        "đồ_ăn rất ngon phục_vụ nhiệt_tình", "quán sạch_sẽ giá hợp_lý sẽ quay_lại",
        "món ăn quá tệ phục_vụ chậm", "đồ_uống nhạt_nhẽo nhân_viên khó_chịu"
    ] * 10
    sample_labels = [1, 1, 0, 0] * 10
    vocab = Vocab(sample_texts, min_freq=1)
    txt_ds = TextDataset(sample_texts, sample_labels, vocab, max_len=50)
    tr_txt = DataLoader(txt_ds, batch_size=8, shuffle=True,  collate_fn=collate_text)
    va_txt = DataLoader(txt_ds, batch_size=8, shuffle=False, collate_fn=collate_text)

    rnn = TextRNN(len(vocab), num_classes=2, emb_dim=32, hidden=32, cell="lstm", bi=True, pool="attn").to(DEVICE)
    print(f"RNN params: {count_params(rnn):,}")
    fit(rnn, tr_txt, va_txt, epochs=2, lr=2e-3, clip=1.0, ckpt="demo_rnn.pt")

    probs, toks, attn = predict_text(rnn, vocab, "đồ_ăn ngon nhưng phục_vụ chậm")
    print("Dự đoán câu mới:", np.round(probs, 3))
    print("Top từ chú ý:", list(zip(toks, np.round(attn, 3))))
