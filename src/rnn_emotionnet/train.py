import tensorflow as tf
from .config import MAX_LEN,MODEL_PATH
import pandas as pd

def make_x(frame):
    return tf.keras.utils.pad_sequences(
        frame.tolist(),
        maxlen=MAX_LEN,
        padding="post",
        truncating="post",
        value=0,
        dtype="int32",
    )
def make_xs(dfs:pd.DataFrame,y=None):
    if y:
        return dfs["train"][y].to_numpy(dtype="int32"),dfs["validation"][y].to_numpy(dtype="int32"),dfs["test"][y].to_numpy(dtype="int32")
    return make_x(dfs["train"]["encoded"]),make_x(dfs["validation"]["encoded"]),make_x(dfs["test"]["encoded"])
    

def lstm(
    vocab_size: int,
    n_classes: int,
    max_len: int | None = None,
    embedding_dim: int = 64,
    lstm_units: int = 64,
    lstm_dropout: float = 0.2,
    dense_units: int = 32,
    dense_dropout: float = 0.3,
    learning_rate: float = 1e-3,
    show_summary: bool = False,
) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(max_len,), dtype="int32"),
        tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
        ),
        tf.keras.layers.LSTM(lstm_units, dropout=lstm_dropout),
        tf.keras.layers.Dense(dense_units, activation="relu"),
        tf.keras.layers.Dropout(dense_dropout),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    if show_summary:
        model.summary()

    return model

def simple_rnn(
    vocab_size: int,
    n_classes: int,
    max_len: int | None = None,
    embedding_dim: int = 64,
    rnn_units: int = 64,
    rnn_dropout: float = 0.2,
    dense_units: int = 32,
    dense_dropout: float = 0.3,
    learning_rate: float = 1e-3,
    show_summary: bool = False,
) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(max_len,), dtype="int32"),
        tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            mask_zero=True,
        ),
        tf.keras.layers.SimpleRNN(rnn_units, dropout=rnn_dropout),
        tf.keras.layers.Dense(dense_units, activation="relu"),
        tf.keras.layers.Dropout(dense_dropout),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    if show_summary:
        model.summary()

    return model
    

def callbacks(path:str):
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
        ),
    ]

   