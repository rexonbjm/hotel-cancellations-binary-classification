# Hotel Cancellations Binary Classification

A machine learning project that predicts whether a hotel booking will be cancelled using a deep neural network with TensorFlow/Keras.

## Project Overview

This project implements a binary classification model to predict hotel booking cancellations. The model is trained on historical hotel booking data and uses various features (numerical and categorical) to determine the probability that a booking will be cancelled.

**Model Performance:**
- Test Accuracy: **86.80%**
- Architecture: Deep Neural Network with 3 hidden layers (512, 256, 128 units)
- Optimizer: Adam
- Framework: TensorFlow/Keras

## Features

- **Data Preprocessing**: Handles both numerical and categorical features with appropriate transformations
  - Numerical features: Imputation (median) + StandardScaler
  - Categorical features: Imputation (most frequent) + OneHotEncoder

- **Advanced Model Architecture**:
  - Batch Normalization for stable training
  - Dropout layers (0.3) for regularization
  - Early stopping to prevent overfitting

- **Interactive Predictions**: Command-line interface to input booking details and get cancellation predictions

## Dataset

The dataset is sourced from [Kaggle](https://www.kaggle.com/datasets/mojtaba142/hotel-booking) and contains hotel booking information with the following features:

### Numerical Features (16)
- lead_time, arrival_date_week_number, arrival_date_day_of_month
- stays_in_weekend_nights, stays_in_week_nights, adults, children, babies
- is_repeated_guest, previous_cancellations, previous_bookings_not_canceled
- booking_changes, days_in_waiting_list, adr, required_car_parking_spaces
- total_of_special_requests

### Categorical Features (9)
- hotel, meal, market_segment, distribution_channel
- reserved_room_type, deposit_type, customer_type, arrival_date_month, country

**Target Variable**: is_canceled (0 = Not Cancelled, 1 = Cancelled)

## Project Structure

```
hotel-cancellations-binary-classification/
├── README.md                    # This file
├── data/
│   └── hotel.csv               # Dataset (not included in repo)
├── notebooks/
│   └── evaluate.ipynb          # Jupyter notebook with full EDA and model training
├── saved_models/
│   ├── preprocessor.pkl        # Fitted sklearn preprocessor
│   └── model.pkl               # Trained Keras model (if saved)
└── src/
    ├── preprocessing.py        # Data preprocessing pipeline
    ├── model.py               # Model training script
    ├── evaluation.py          # Model evaluation and architecture testing
    └── user_input.py          # Interactive prediction interface
```

## Installation

### Prerequisites
- Python 3.8+
- pip or conda

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/hotel-cancellations-binary-classification.git
cd hotel-cancellations-binary-classification
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Data Preprocessing

Prepare and preprocess the data:
```bash
python src/preprocessing.py
```

This will create a preprocessor pipeline and save it to `saved_models/preprocessor.pkl`.

### 2. Model Training

Train the neural network model:
```bash
python src/model.py
```

This trains the model on preprocessed data and saves it to `saved_models/`.

### 3. Model Evaluation

Evaluate different model architectures and compare performance:
```bash
python src/evaluation.py
```

### 4. Interactive Predictions

Use the trained model to make predictions on new bookings:
```bash
python src/user_input.py
```

You'll be prompted to enter booking details, and the model will predict the cancellation probability.

### 5. Jupyter Notebook

Explore the full data analysis and model development in the Jupyter notebook:
```bash
jupyter notebook notebooks/evaluate.ipynb
```

## Model Architecture

```
Input Layer: (X_train features)
  ↓
Batch Normalization
  ↓
Dense(512, relu) → Dropout(0.3) → Batch Normalization
  ↓
Dense(256, relu) → Dropout(0.3) → Batch Normalization
  ↓
Dense(128, relu) → Dropout(0.3) → Batch Normalization
  ↓
Dense(1, sigmoid) [Output Layer]
```

## Dependencies

- pandas >= 1.0.0
- tensorflow >= 2.0.0
- keras >= 2.3.0
- scikit-learn >= 0.22.0
- matplotlib >= 3.0.0
- joblib >= 0.14.0

See `requirements.txt` for exact versions.

## Results

The model was optimized through extensive experimentation with different architectures. The best performing configuration includes:

- **Architecture**: [512, 256, 128] hidden units
- **Optimizer**: Adam
- **Batch Size**: 32
- **Epochs**: 20 (with early stopping)
- **Regularization**: Dropout (0.3) + Batch Normalization
- **Test Accuracy**: 86.80%

### Model Comparison Results
| Configuration | Optimizer | Accuracy |
|---|---|---|
| Wider & Deeper (512, 256, 128) | Adam | **86.80%** |
| Wider & Deeper w/ Dropout | Adam | 86.67% |
| Wider & Deeper | Adam | 86.50% |
| Basic (64, 32) | Adam | 86.33% |
| Wider & Deeper | SGD | 85.83% |

## Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Ensemble methods (stacking, voting)
- [ ] Feature engineering and selection
- [ ] Cross-validation for more robust evaluation
- [ ] Model deployment to production API
- [ ] Explainability analysis (SHAP, LIME)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or suggestions, please open an issue on the GitHub repository.

---

**Last Updated**: January 2026
