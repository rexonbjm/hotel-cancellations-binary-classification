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
hotelcsv_location = "/Users/rekson/Documents/ml-projects/hotel-cancellations-binary-classification/data/hotel.csv"
hotel_data = pd.read_csv(hotelcsv_location)

#preprocessing
preprocessor = joblib.load("saved_models/preprocessor.pkl")
X = hotel_data.drop('is_canceled', axis=1)
y = hotel_data['is_canceled']
X_processed = preprocessor.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

#building the best model: Config: [512, 256, 128], Accuracy: 0.8680, optimizer=adam, dropout=0.3
model=keras.Sequential([
    layers.InputLayer(shape=(X_train.shape[1],)),
    layers.BatchNormalization(),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.BatchNormalization(),
    layers.Dense(1)
])

#model optimizing
model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

#model training
early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, min_delta=0.001, restore_best_weights=True)
model.fit(X_train, y_train,
              epochs=20,
              batch_size=32,
              verbose=0,
              callbacks=[early_stopping],
              validation_data=(X_test, y_test))


#model testing
preds = model.predict(X_test)
print(preds)

#save model
joblib.dump(model, "saved_models/model.pkl")