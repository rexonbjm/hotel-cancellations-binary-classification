import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
import joblib

#loading the csv
hotelcsv_location = "/Users/rekson/Documents/ml-projects/hotel-cancellations-binary-classification/data/hotel.csv"
hotel_data = pd.read_csv(hotelcsv_location)

# Preprocessing
numerical_features = ['lead_time', 'arrival_date_week_number', 'arrival_date_day_of_month',
                      'stays_in_weekend_nights', 'stays_in_week_nights', 'adults', 'children',
                      'babies', 'is_repeated_guest', 'previous_cancellations', 'previous_bookings_not_canceled',
                      'booking_changes', 'days_in_waiting_list', 'adr', 'required_car_parking_spaces',
                      'total_of_special_requests']
categorical_features = ['hotel', 'meal', 'market_segment', 'distribution_channel',
                        'reserved_room_type', 'deposit_type', 'customer_type', 'arrival_date_month',
                        'country']
preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), numerical_features),
    (make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), categorical_features)
)
joblib.dump(preprocessor, "saved_models/preprocessor.pkl")
