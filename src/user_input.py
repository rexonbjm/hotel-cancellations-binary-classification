import pandas as pd
import tensorflow
from tensorflow import keras
import matplotlib.pyplot as plt
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
import joblib

#loading the csv
hotelcsv_location = "C:\\Users\\rex\\Documents\\ml_projects\\classification_hotelcancle\\data\\hotel.csv"
hotel_data = pd.read_csv(hotelcsv_location)

#preprocessing
preprocessor = joblib.load("saved_models/preprocessor..pkl")
X = hotel_data.drop('is_canceled', axis=1)
y = hotel_data['is_canceled']
X_processed = preprocessor.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

#load model
model = joblib.load("saved_models/model.pkl")

# Function to get user input and make prediction
def predict_cancellation():
    """
    Get user input for hotel booking features and predict cancellation
    """
    print("=== Hotel Cancellation Prediction ===\n")
    
    # Collect numerical features
    print("Enter Numerical Features:")
    numerical_data = {
        'lead_time': int(input("Lead time (days): ")),
        'arrival_date_week_number': int(input("Arrival week number (1-53): ")),
        'arrival_date_day_of_month': int(input("Arrival day of month (1-31): ")),
        'stays_in_weekend_nights': int(input("Weekend nights: ")),
        'stays_in_week_nights': int(input("Week nights: ")),
        'adults': int(input("Number of adults: ")),
        'children': int(input("Number of children: ")),
        'babies': int(input("Number of babies: ")),
        'is_repeated_guest': int(input("Is repeated guest (0/1): ")),
        'previous_cancellations': int(input("Previous cancellations: ")),
        'previous_bookings_not_canceled': int(input("Previous bookings not canceled: ")),
        'booking_changes': int(input("Booking changes: ")),
        'days_in_waiting_list': int(input("Days in waiting list: ")),
        'adr': float(input("Average Daily Rate (ADR): ")),
        'required_car_parking_spaces': int(input("Required car parking spaces: ")),
        'total_of_special_requests': int(input("Total special requests: "))
    }
    
    # Collect categorical features
    print("\nEnter Categorical Features:")
    categorical_data = {
        'hotel': input("Hotel type (City Hotel/Resort Hotel): "),
        'meal': input("Meal plan (BB/HB/FB/SC): "),
        'market_segment': input("Market segment: "),
        'distribution_channel': input("Distribution channel: "),
        'reserved_room_type': input("Reserved room type: "),
        'deposit_type': input("Deposit type (No Deposit/Refundable/Non Refund): "),
        'customer_type': input("Customer type (Transient/Contract/Transient-Party/Group): "),
        'arrival_date_month': input("Arrival month (January-December): "),
        'country': input("Country code: ")
    }
    
    # Combine data
    user_data = {**numerical_data, **categorical_data}
    
    # Create DataFrame with same structure as training data
    user_df = pd.DataFrame([user_data])
    
    # Preprocess using the same preprocessor
    user_processed = preprocessor.transform(user_df)
    
    # Make prediction
    prediction = model.predict(user_processed, verbose=0)
    probability = prediction[0][0]
    
    # Display result
    print("\n=== Prediction Result ===")
    print(f"Cancellation Probability: {probability:.4f}")
    
    if probability > 0.5:
        print(f"Prediction: WILL CANCEL (Confidence: {probability*100:.2f}%)")
    else:
        print(f"Prediction: WILL NOT CANCEL (Confidence: {(1-probability)*100:.2f}%)")
    
    return probability

# Run prediction
predict_cancellation()