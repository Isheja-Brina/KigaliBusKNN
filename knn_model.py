
# KNN MODEL: TRAINING, TESTING AND VISUALISATION

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Load the dataset
data = pd.read_csv("kigali_bus_waiting_data.csv")

features = [
    "people_waiting",
    "traffic_level",
    "buses_recently_arrived",
    "bus_lane_active",
    "scheduled_interval_min",
    "peak_period",
    "route_type"
]

X = data[features]
y = data["waiting_category"]


def train_model():

    # Split data: 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale the features because KNN uses distances
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create and train the KNN classifier
    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(X_train_scaled, y_train)

    # Test the model on data it has not trained on
    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    print("\nKNN MODEL RESULTS")
    print("-------------------------")
    print("Dataset size:", len(data))
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return model, scaler, accuracy


def create_graph():

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")

    short_wait = data[data["waiting_category"] == 0]
    long_wait = data[data["waiting_category"] == 1]

    ax.scatter(
        short_wait["people_waiting"],
        short_wait["scheduled_interval_min"],
        short_wait["traffic_level"],
        label="Short wait",
        marker="o"
    )

    ax.scatter(
        long_wait["people_waiting"],
        long_wait["scheduled_interval_min"],
        long_wait["traffic_level"],
        label="Long wait",
        marker="^"
    )

    ax.set_xlabel("People Waiting")
    ax.set_ylabel("Scheduled Interval (min)")
    ax.set_zlabel("Traffic Level")

    ax.set_title("Bus Waiting-Time Classification")
    ax.legend()

    fig.tight_layout()

    return fig


# Run this file directly to see the results and graph
if __name__ == "__main__":

    train_model()

    graph = create_graph()
    plt.show()
