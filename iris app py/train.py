import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
print("Loading Iris dataset...")

data = []
with open("iris.data", "r") as f:
    for line in f:
        line = line.strip()
        if line == "":
            continue
        parts = line.split(",")
        features = list(map(float, parts[:4]))
        label_str = parts[4]
        if label_str == "Iris-setosa":
            label = 0
        elif label_str == "Iris-versicolor":
            label = 1
        else:
            label = 2
        data.append(features + [label])

data = np.array(data)
X = data[:, :4]   # 4 features
y = data[:, 4].astype(int)  # labels 0, 1, 2

print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Classes: {np.unique(y)} → 0=Setosa, 1=Versicolor, 2=Virginica")

# ─── 2. Normalize ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\nScaler Mean: {scaler.mean_.tolist()}")
print(f"Scaler Std:  {scaler.scale_.tolist()}")

# ─── 3. Train/Test Split ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain samples: {len(X_train)}, Test samples: {len(X_test)}")

# ─── 4. Build MLP Model ───────────────────────────────────────────────────────
model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation='relu', input_shape=(4,), name="hidden"),
    tf.keras.layers.Dense(3, activation='softmax', name="output")
], name="IrisMLP")

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─── 5. Train ─────────────────────────────────────────────────────────────────
print("\nTraining model...")
history = model.fit(
    X_train, y_train,
    epochs=150,
    batch_size=16,
    validation_split=0.1,
    verbose=1
)

# ─── 6. Evaluate ──────────────────────────────────────────────────────────────
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%")
print(f"   Test Loss:     {loss:.4f}")

# ─── 7. Export Weights (for index.tsx) ────────────────────────────────────────
W1, B1 = model.get_layer("hidden").get_weights()
W2, B2 = model.get_layer("output").get_weights()

print("\n" + "="*60)
print("COPY THESE INTO YOUR index.tsx")
print("="*60)
print(f"\nconst MEAN = {scaler.mean_.tolist()};")
print(f"const STD  = {scaler.scale_.tolist()};")
print(f"\nconst W1 = {W1.tolist()};")
print(f"const B1 = {B1.tolist()};")
print(f"\nconst W2 = {W2.tolist()};")
print(f"const B2 = {B2.tolist()};")

# ─── 8. Convert to TFLite ────────────────────────────────────────────────────
print("\nConverting to TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("iris_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Saved: iris_model.tflite")

# ─── 9. Verify TFLite ─────────────────────────────────────────────────────────
interpreter = tf.lite.Interpreter(model_path="iris_model.tflite")
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Test with one sample
sample = X_test[0:1].astype(np.float32)
interpreter.set_tensor(input_details[0]['index'], sample)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])

classes = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
predicted = classes[np.argmax(output)]
actual    = classes[y_test[0]]

print(f"\n🔍 TFLite Test Prediction:")
print(f"   Predicted : {predicted}")
print(f"   Actual    : {actual}")
print(f"   Probs     : {output[0].tolist()}")
print("\n✅ All done! Submit: train_iris.py + iris_model.tflite")