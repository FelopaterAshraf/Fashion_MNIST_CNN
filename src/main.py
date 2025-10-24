import os, numpy as np, matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from .utils import load_data, build_model, prepare_array, LABELS

def train(epochs=5, out_path="models/model.h5"):
    (x_tr, y_tr), _ = load_data()
    model = build_model()
    hist = model.fit(x_tr, y_tr, epochs=epochs, validation_split=0.1, verbose=2)
    model.save(out_path)
    np.save("models/history.npy", hist.history)
    print("Model saved!")

def predict():

    # Load trained model and test data
    model = load_model("models/model.h5")
    (_, _), (x_test, y_test) = load_data()

    # Pick a random test image
    idx = np.random.randint(0, len(x_test))
    x = x_test[idx:idx+1]
    y_true = y_test[idx]

    # Predict
    probs = model.predict(x, verbose=0)[0]
    pred = np.argmax(probs)

    # Show result
    print(f"True class: {LABELS[y_true]}")
    print(f"Predicted class: {LABELS[pred]}")
    plt.imshow(x[0, ..., 0], cmap='gray')
    plt.title(f"True: {LABELS[y_true]} / Pred: {LABELS[pred]}")
    plt.axis('off')
    plt.show()

    return LABELS[pred]
