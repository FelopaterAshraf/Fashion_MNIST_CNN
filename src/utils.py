import numpy as np
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras import layers, models

LABELS = ["T-shirt/top","Trouser","Pullover","Dress","Coat",
          "Sandal","Shirt","Sneaker","Bag","Ankle boot"]

def load_data():
    (x_tr, y_tr), (x_te, y_te) = fashion_mnist.load_data()
    x_tr = (x_tr / 255.0)[..., None]
    x_te = (x_te / 255.0)[..., None]
    return (x_tr, y_tr), (x_te, y_te)

def build_model():
    m = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    m.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
    return m

def prepare_array(arr):
    x = np.array(arr, dtype="float32")
    if x.ndim == 2: x = x[None, ..., None]
    elif x.ndim == 3: x = x[..., None]
    return x / 255.0 if x.max() > 1 else x

