import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, confusion_matrix

def train_and_eval(model, tr_data, te_data, epochs=10, lr=1e-3, bs=64, clipnorm=None):
    opt = keras.optimizers.Adam(learning_rate=lr, clipnorm=clipnorm)
    model.compile(optimizer=opt, loss="categorical_crossentropy", metrics=["accuracy"])
    es = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    if isinstance(tr_data, tuple):
        model.fit(tr_data[0], tr_data[1], validation_split=0.2,
                  epochs=epochs, batch_size=bs, callbacks=[es])
        probs = model.predict(te_data[0], verbose=0)
        y_true = np.argmax(te_data[1], axis=1)
    else:
        tr_ds, va_ds = tr_data
        model.fit(tr_ds, validation_data=va_ds, epochs=epochs, callbacks=[es])
        probs = model.predict(te_data, verbose=0)
        y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in te_data])

    y_pred = np.argmax(probs, axis=1)
    print(f"TEST Acc: {(y_true == y_pred).mean()*100:.2f}%")
    print(classification_report(y_true, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    return y_true, y_pred

def load_image_data(source, img_size=(32, 32), bs=64):
    if not os.path.isdir(source):
        if source.endswith(".npz"):
            d = np.load(source)
            X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
        else:
            ds_map = {
                "mnist": keras.datasets.mnist,
                "fashion_mnist": keras.datasets.fashion_mnist,
                "cifar10": keras.datasets.cifar10,
                "cifar100": keras.datasets.cifar100,
            }
            (X_tr, y_tr), (X_te, y_te) = ds_map[source].load_data()

        if X_tr.ndim == 3:
            X_tr, X_te = X_tr[..., None], X_te[..., None]
        X_tr, X_te = X_tr.astype("float32") / 255.0, X_te.astype("float32") / 255.0
        y_tr, y_te = y_tr.squeeze(), y_te.squeeze()

        n_cls = int(y_tr.max()) + 1
        return (X_tr, to_categorical(y_tr, n_cls)), (X_te, to_categorical(y_te, n_cls)), X_tr.shape[1:], n_cls

    tr_dir = os.path.join(source, "train") if os.path.isdir(os.path.join(source, "train")) else source
    te_dir = os.path.join(source, "test")  if os.path.isdir(os.path.join(source, "test"))  else None

    tr_ds = keras.utils.image_dataset_from_directory(
        tr_dir, validation_split=0.2, subset="training", seed=42,
        image_size=img_size, batch_size=bs, label_mode="categorical")
    va_ds = keras.utils.image_dataset_from_directory(
        tr_dir, validation_split=0.2, subset="validation", seed=42,
        image_size=img_size, batch_size=bs, label_mode="categorical")
    te_ds = keras.utils.image_dataset_from_directory(
        te_dir, shuffle=False, image_size=img_size, batch_size=bs, label_mode="categorical"
    ) if te_dir else va_ds

    n_cls = len(tr_ds.class_names)
    norm = layers.Rescaling(1.0 / 255.0)
    tr_ds, va_ds, te_ds = tr_ds.map(lambda x, y: (norm(x), y)), va_ds.map(lambda x, y: (norm(x), y)), te_ds.map(lambda x, y: (norm(x), y))
    return (tr_ds, va_ds), te_ds, (*img_size, 3), n_cls

def build_cnn(input_shape, num_classes, base=32, augment=False):
    m = models.Sequential([layers.Input(shape=input_shape)])
    if augment:
        m.add(layers.RandomFlip("horizontal"))
        m.add(layers.RandomTranslation(0.1, 0.1))
    for k in [1, 2, 4]:
        m.add(layers.Conv2D(base * k, 3, padding="same", activation="relu"))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D(2))
        m.add(layers.Dropout(0.25))
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(num_classes, activation="softmax"))
    return m

def load_text_data(tr_csv, te_csv, text_col="text", label_col="label", vocab_size=10000, max_len=200):
    dtr, dte = pd.read_csv(tr_csv), pd.read_csv(te_csv)
    tok = Tokenizer(num_words=vocab_size, oov_token="<unk>", filters='!"#$%&()*+,-./:;<=>?@[\\]^`{|}~\t\n')
    tok.fit_on_texts(dtr[text_col].astype(str))

    X_tr = pad_sequences(tok.texts_to_sequences(dtr[text_col].astype(str)), maxlen=max_len, padding="post")
    X_te = pad_sequences(tok.texts_to_sequences(dte[text_col].astype(str)), maxlen=max_len, padding="post")
    n_cls = int(dtr[label_col].max()) + 1
    return (X_tr, to_categorical(dtr[label_col], n_cls)), (X_te, to_categorical(dte[label_col], n_cls)), n_cls, tok

def build_rnn(vocab_size, num_classes, emb=64, hid=64, cell="lstm", bi=True):
    rnn_cls = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM, "gru": layers.GRU}[cell]
    rnn = layers.Bidirectional(rnn_cls(hid)) if bi else rnn_cls(hid)
    return models.Sequential([
        layers.Embedding(vocab_size, emb, mask_zero=True),
        layers.Dropout(0.3),
        rnn,
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")
    ])

if __name__ == "__main__":
    keras.utils.set_random_seed(42)
    print("Ready.")
