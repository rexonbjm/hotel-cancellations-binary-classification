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

#importing the preprocessed files
preprocessor = joblib.load("saved_models/preprocessor.pkl")

#preprocessing
X = hotel_data.drop('is_canceled', axis=1)
y = hotel_data['is_canceled']
X_processed = preprocessor.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

#using iteration to find the best units in hidden layers
# Define a function that builds and tests models with different architectures
def test_architecture(num_layers, units_per_layer, optimizer_name='Adam'):
    """
    Build and test a model with specified architecture
    
    Args:
        num_layers: number of hidden layers
        units_per_layer: list of units for each layer (e.g., [256, 128, 64])
        optimizer_name: optimizer to use
    """
    # Build model dynamically
    model = keras.Sequential([
        layers.InputLayer(shape=(X_train.shape[1],))
    ])
    
    # Add hidden layers
    for units in units_per_layer:
        model.add(layers.Dense(units, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.3))  # Optional: add dropout
    
    # Output layer
    model.add(layers.Dense(1, activation='sigmoid'))
    
    # Compile
    optimizer = getattr(keras.optimizers, optimizer_name)()
    model.compile(optimizer=optimizer,
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    # Train
    early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
    model.fit(X_train, y_train,
              epochs=20,
              batch_size=32,
              verbose=0,
              callbacks=[early_stopping],
              validation_data=(X_test, y_test))
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    return test_accuracy

# Test multiple architectures
results = []

# Iterate through different layer configurations
layer_configs = [
    [64, 32],
    [128, 64],
    [256, 128, 64],
    [256, 256, 128],
    [512, 256, 128],
]

for config in layer_configs:
    accuracy = test_architecture(len(config), config, 'Adam')
    results.append({
        'layers': config,
        'test_accuracy': accuracy
    })
    print(f'Config: {config}, Accuracy: {accuracy:.4f}')

# Display as dataframe for easy comparison
import pandas as pd
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('test_accuracy', ascending=False)
print(results_df)