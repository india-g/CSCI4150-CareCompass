import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

RANDOM_STATE = 4150
N_SAMPLES = 350


# Generate synthetic training data
def generate_training_data():
    np.random.seed(RANDOM_STATE)

    pain = np.random.uniform(0, 10, N_SAMPLES)
    duration = np.random.uniform(0, 10, N_SAMPLES)

    boundary = 8.5 - 0.08 * pain**2
    noise = np.random.normal(0, 0.5, N_SAMPLES)

    y = (duration + noise > boundary).astype(int)
    X = np.column_stack((pain, duration))

    return X, y


# Train neural network
def train_model():
    X, y = generate_training_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.35,
        random_state=RANDOM_STATE,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    model.fit(X_train_scaled, y_train)

    accuracy = accuracy_score(
        y_test, model.predict(X_test_scaled)
    )

    print(f"Neural network accuracy: {accuracy:.2%}")

    return model, scaler


# Initialize model once
model, scaler = train_model()


# Classify PDS coordinates
def predict(pain, duration):
    coordinates = np.array([[pain, duration]], dtype=float)

    if not np.isfinite(coordinates).all():
        raise ValueError("Invalid PDS coordinates")

    if not (0 <= pain <= 10 and 0 <= duration <= 10):
        raise ValueError("Coordinates outside model range")

    scaled_coordinates = scaler.transform(coordinates)

    prediction = model.predict(scaled_coordinates)

    return int(prediction[0])


# Standalone testing
if __name__ == "__main__":
    print("Prediction for (2, 8):", predict(2, 8))
    print("Prediction for (3, 1):", predict(3, 1))
    print("Prediction for (8, 5):", predict(8, 5))