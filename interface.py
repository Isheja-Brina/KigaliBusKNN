
# KIGALI MOBILITY - BUS WAITING-TIME PREDICTOR

import tkinter as tk
from tkinter import messagebox, ttk

import pandas as pd

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from knn_model import create_graph, train_model, features


# Train the model
model, scaler, accuracy = train_model()


# Colours
NAVY = "#142B4A"
BLUE = "#244D78"
YELLOW = "#F2B84B"
WHITE = "#FFFFFF"
LIGHT = "#F1F4F8"
GREY = "#64748B"
GREEN = "#16845B"
RED = "#D94A45"


# Main window
root = tk.Tk()
root.title("Kigali Mobility | Bus Wait Predictor")
root.geometry("1150x740")
root.configure(bg=LIGHT)


# Header
header = tk.Frame(root, bg=NAVY, height=96)
header.pack(fill="x")
header.pack_propagate(False)

tk.Label(
    header,
    text="KIGALI MOBILITY",
    font=("Arial", 11, "bold"),
    bg=NAVY,
    fg=YELLOW
).pack(anchor="w", padx=25, pady=(14, 2))

tk.Label(
    header,
    text="Bus Waiting-Time Predictor",
    font=("Arial", 22, "bold"),
    bg=NAVY,
    fg=WHITE
).pack(anchor="w", padx=25)

tk.Label(
    header,
    text="A machine-learning view of public transport waiting conditions",
    font=("Arial", 10),
    bg=NAVY,
    fg="#D5E1EF"
).pack(anchor="w", padx=25)


# Dashboard layout
content = tk.Frame(root, bg=LIGHT)
content.pack(fill="both", expand=True, padx=20, pady=16)


# Left panel
left_panel = tk.Frame(content, bg=WHITE, width=345)
left_panel.pack(side="left", fill="y", padx=(0, 15))
left_panel.pack_propagate(False)

tk.Label(
    left_panel,
    text="JOURNEY CONDITIONS",
    font=("Arial", 13, "bold"),
    bg=WHITE,
    fg=NAVY
).pack(anchor="w", padx=18, pady=(14, 2))

tk.Label(
    left_panel,
    text="Enter the current bus-stop situation.",
    font=("Arial", 9),
    bg=WHITE,
    fg=GREY
).pack(anchor="w", padx=18, pady=(0, 8))


# Create a numerical input field
def add_input(label_text, default_value):

    tk.Label(
        left_panel,
        text=label_text,
        font=("Arial", 10),
        bg=WHITE,
        fg=NAVY
    ).pack(anchor="w", padx=18, pady=(5, 2))

    entry = ttk.Entry(left_panel, width=30)
    entry.pack(padx=18, fill="x")
    entry.insert(0, str(default_value))

    return entry


# Create a dropdown input field
def add_choice(label_text, values, default_value):

    tk.Label(
        left_panel,
        text=label_text,
        font=("Arial", 10),
        bg=WHITE,
        fg=NAVY
    ).pack(anchor="w", padx=18, pady=(5, 2))

    box = ttk.Combobox(
        left_panel,
        values=values,
        state="readonly"
    )

    box.pack(padx=18, fill="x")
    box.set(default_value)

    return box


# Input fields
people_entry = add_input("People waiting (3–60)", 20)

traffic_box = add_choice(
    "Traffic level",
    ["Low", "Medium", "High"],
    "Medium"
)

buses_entry = add_input(
    "Buses observed in last 15 minutes (0–4)",
    2
)

lane_box = add_choice(
    "Bus-only lane active?",
    ["No", "Yes"],
    "No"
)

interval_entry = add_input(
    "Scheduled interval in minutes (5–30)",
    15
)

peak_box = add_choice(
    "Travel period",
    ["Off-peak", "Peak"],
    "Peak"
)

route_box = add_choice(
    "Route type",
    ["Other route", "Major corridor"],
    "Major corridor"
)


# Prediction result card
result_card = tk.Frame(
    left_panel,
    bg="#EAF0F7"
)

result_card.pack(fill="x", padx=18, pady=12)

tk.Label(
    result_card,
    text="MODEL RESULT",
    font=("Arial", 9, "bold"),
    bg="#EAF0F7",
    fg=GREY
).pack(anchor="w", padx=12, pady=(8, 2))

result_label = tk.Label(
    result_card,
    text="Ready to predict",
    font=("Arial", 15, "bold"),
    bg="#EAF0F7",
    fg=NAVY
)

result_label.pack(anchor="w", padx=12)

explanation_label = tk.Label(
    result_card,
    text="Enter conditions and select Predict.",
    font=("Arial", 9),
    bg="#EAF0F7",
    fg=GREY,
    wraplength=275,
    justify="left"
)

explanation_label.pack(
    anchor="w",
    padx=12,
    pady=(3, 8)
)


# Predict the waiting category
def predict_wait():

    try:
        raw_people = people_entry.get().strip()
        raw_buses = buses_entry.get().strip()
        raw_interval = interval_entry.get().strip()

        if not raw_people or not raw_buses or not raw_interval:
            raise ValueError("Please fill in all numerical fields.")

        people = int(raw_people)
        buses = int(raw_buses)
        interval = int(raw_interval)

        if not 3 <= people <= 60:
            raise ValueError(
                "People waiting must be between 3 and 60."
            )

        if not 0 <= buses <= 4:
            raise ValueError(
                "Buses observed must be between 0 and 4."
            )

        if not 5 <= interval <= 30:
            raise ValueError(
                "Scheduled interval must be between 5 and 30 minutes."
            )

        traffic_values = {
            "Low": 1,
            "Medium": 2,
            "High": 3
        }

        traffic = traffic_values[traffic_box.get()]

        lane = 1 if lane_box.get() == "Yes" else 0

        peak = 1 if peak_box.get() == "Peak" else 0

        route = (
            1 if route_box.get() == "Major corridor"
            else 0
        )

        # Arrange the inputs in the model's feature order
        input_data = pd.DataFrame(
            [[
                people,
                traffic,
                buses,
                lane,
                interval,
                peak,
                route
            ]],
            columns=features
        )

        # Scale the new observation before prediction
        input_scaled = scaler.transform(input_data)

        prediction = model.predict(input_scaled)[0]

        if prediction == 0:

            result_label.config(
                text="SHORT WAIT",
                fg=GREEN
            )

            explanation_label.config(
                text="The model classifies these conditions as a wait of 15 minutes or less.",
                fg=GREEN
            )

        else:

            result_label.config(
                text="LONG WAIT",
                fg=RED
            )

            explanation_label.config(
                text="The model classifies these conditions as a wait longer than 15 minutes.",
                fg=RED
            )

    except ValueError as error:

        messagebox.showerror(
            "Check your inputs",
            str(error)
        )


# Reset the input fields
def reset_inputs():

    people_entry.delete(0, tk.END)
    people_entry.insert(0, "20")

    buses_entry.delete(0, tk.END)
    buses_entry.insert(0, "2")

    interval_entry.delete(0, tk.END)
    interval_entry.insert(0, "15")

    traffic_box.set("Medium")
    lane_box.set("No")
    peak_box.set("Peak")
    route_box.set("Major corridor")

    result_label.config(
        text="Ready to predict",
        fg=NAVY
    )

    explanation_label.config(
        text="Enter conditions and select Predict.",
        fg=GREY
    )


# Buttons
button_frame = tk.Frame(
    left_panel,
    bg=WHITE
)

button_frame.pack(
    fill="x",
    padx=18,
    pady=(0, 14)
)

tk.Button(
    button_frame,
    text="PREDICT",
    command=predict_wait,
    bg=NAVY,
    fg=WHITE,
    activebackground=BLUE,
    activeforeground=WHITE,
    font=("Arial", 10, "bold"),
    relief="flat",
    padx=15,
    pady=8
).pack(
    side="left",
    expand=True,
    fill="x",
    padx=(0, 5)
)

tk.Button(
    button_frame,
    text="RESET",
    command=reset_inputs,
    bg="#E5EAF0",
    fg=NAVY,
    font=("Arial", 10, "bold"),
    relief="flat",
    padx=12,
    pady=8
).pack(
    side="right",
    expand=True,
    fill="x",
    padx=(5, 0)
)


# Right panel
right_panel = tk.Frame(
    content,
    bg=WHITE
)

right_panel.pack(
    side="right",
    fill="both",
    expand=True
)

tk.Label(
    right_panel,
    text="WAITING-TIME PATTERNS",
    font=("Arial", 13, "bold"),
    bg=WHITE,
    fg=NAVY
).pack(
    anchor="w",
    padx=18,
    pady=(14, 2)
)

tk.Label(
    right_panel,
    text="Explore how the dataset's conditions relate to waiting categories.",
    font=("Arial", 9),
    bg=WHITE,
    fg=GREY
).pack(
    anchor="w",
    padx=18,
    pady=(0, 5)
)


# Display the Matplotlib graph
figure = create_graph()

canvas = FigureCanvasTkAgg(
    figure,
    master=right_panel
)

canvas.draw()

canvas.get_tk_widget().pack(
    fill="both",
    expand=True,
    padx=10,
    pady=5
)


# Model information
footer = tk.Frame(
    right_panel,
    bg=NAVY
)

footer.pack(
    fill="x",
    padx=15,
    pady=(0, 14)
)

tk.Label(
    footer,
    text=f"KNN MODEL  |  5 NEIGHBOURS  |  TEST ACCURACY: {accuracy * 100:.1f}%",
    font=("Arial", 10, "bold"),
    bg=NAVY,
    fg=YELLOW
).pack(pady=9)


# Start the interface
root.mainloop()
