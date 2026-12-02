# Kigali-Bus Wait-Predictor


## About the Project
Kigali Mobility is a machine learning project developed to address a daily public transport challenge in Kigali, Rwanda: predicting bus waiting times.

The project uses the **K-Nearest Neighbours (KNN)** algorithm to estimate bus waiting times based on transport-related conditions.

## Problem Being Solved
Passengers often experience uncertainty when waiting for buses. This project explores how machine learning can use transport data to provide estimated waiting times and support better travel planning.

## Features Used
The model considers the following factors:

- Number of people waiting
- Traffic level
- Number of buses arriving in the last 15 minutes
- Whether a bus lane is active
- Scheduled bus interval
- Whether it is peak time
- Whether the route is a major corridor

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Tkinter

## How It Works
The model uses the K-Nearest Neighbours algorithm to compare transport conditions with examples in the dataset and generate a prediction.

The project includes a Python interface, a KNN model, and a CSV dataset.

## Project Files
- `interface.py` – User interface
- `knn_model.py` – KNN model and prediction logic
- `requirements.txt` – Required Python libraries
- `kigali_bus_waiting_data.csv` – Dataset used by the project

## Project Goal
To explore how machine learning can contribute to smarter, more reliable and data-driven public transport solutions in Kigali.

## Author
Developed as a computer science student learning machine learning

