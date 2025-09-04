import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from imblearn.over_sampling import RandomOverSampler
import matplotlib.pyplot as plt
import seaborn as sns

# loading dataset
data = pd.read_csv("forestfires.csv")

# replaces any null values, not necessary for this dataset
if data.isnull().any().any():
    print("WARNING: Missing values in dataset. Filling with zeros.")
    data = data.fillna(0)

# bins area in fire intensity classification
def fire_size_class(area):
    if area == 0:
        return 'none'
    elif area <= 10:
        return 'small'
    elif area <= 1000:
        return 'medium'
    else:
        return 'large'

# add new column fire_class for classification
data['fire_class'] = data['area'].apply(fire_size_class)

# one-hot encode categorical features
categorical_cols = ['month', 'day']
encoder = OneHotEncoder(sparse_output=False, drop='first')
encoded_cats = encoder.fit_transform(data[categorical_cols])
encoded_cat_df = pd.DataFrame(encoded_cats, columns=encoder.get_feature_names_out())

# combine with numerical features
numerical_cols = data.drop(columns=categorical_cols + ['fire_class', 'area']).reset_index(drop=True)
data_preprocessed = pd.concat([numerical_cols, encoded_cat_df], axis=1)

# store training columns for user input alignment
training_columns = data_preprocessed.columns

# normalize features
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_preprocessed)

# classification data
print("\n===== CLASSIFICATION MODEL TRAINING =====")
X_class = data_scaled
y_class = data['fire_class']

# check class distribution before oversampling
print("\nClass Distribution Before Oversampling:")
print(pd.Series(y_class).value_counts().to_string())

# balance the classes using RandomOverSampler
ros = RandomOverSampler(random_state=42)
X_class_resampled, y_class_resampled = ros.fit_resample(X_class, y_class)

# print class distribution after oversampling
print("\nClass Distribution After Oversampling:")
print(pd.Series(y_class_resampled).value_counts().to_string())

# split into train and test
X_class_train, X_class_test, y_class_train, y_class_test = train_test_split(
    X_class_resampled, y_class_resampled, test_size=0.2, random_state=42
)

# train classifier
rf_classifier = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
rf_classifier.fit(X_class_train, y_class_train)

# evaluate classifier
print("\nClassification Report:")
y_class_pred = rf_classifier.predict(X_class_test)
print(classification_report(y_class_test, y_class_pred))

print("\nConfusion Matrix:")
conf_matrix = confusion_matrix(y_class_test, y_class_pred, labels=['none', 'small', 'medium', 'large'])
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['none', 'small', 'medium', 'large'], yticklabels=['none', 'small', 'medium', 'large'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Fire Size Classification Confusion Matrix')
plt.show(block=False)

# regression model data
print("\n===== REGRESSION MODEL TRAINING =====")
X_reg = data_scaled
y_reg = data['area']

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# train regressor
rf_regressor = RandomForestRegressor(n_estimators=200, random_state=42)
rf_regressor.fit(X_reg_train, y_reg_train)

# evaluate regressor
print("\nRegression Metrics:")
y_reg_pred = rf_regressor.predict(X_reg_test)
mse = mean_squared_error(y_reg_test, y_reg_pred)
r2 = r2_score(y_reg_test, y_reg_pred)
print(f"{'Mean Squared Error':<25}: {mse:.2f}")
print(f"{'R^2 Score':<25}: {r2:.2f}")

# getting user input for predictions
def get_user_input():
    print("\n===== INPUT WILDFIRE DATA =====")
    print("Enter data for prediction (press Enter to use default values)")
    features = {}

    # valid options for categorical inputs
    valid_months = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
    valid_days = ['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun']

    # default values based on typical ranges/averages in UCI Forest Fires dataset
    defaults = {
        'X': 5,  # Range: 1-9
        'Y': 5,  # Range: 2-9
        'FFMC': 90.0,  # Range: 18.7-96.2
        'DMC': 50.0,  # Range: 1.1-291.3
        'DC': 400.0,  # Range: 7.9-860.6
        'ISI': 10.0,  # Range: 0.0-56.1
        'temp': 20.0,  # Range: 2.2-33.3
        'RH': 50.0,  # Range: 15-100
        'wind': 4.0,  # Range: 0.4-9.4
        'rain': 0.0  # Range: 0.0-6.4
    }

    # helper function for numerical input with retries
    def get_numeric_input(prompt, default, min_val=None, max_val=None):
        while True:
            try:
                user_input = input(f"{prompt:<35} (default: {default}): ").strip()
                if user_input == "":
                    return default
                value = float(user_input)
                if (min_val is not None and value < min_val) or (max_val is not None and value > max_val):
                    print(f"Value must be between {min_val} and {max_val}. Try again.")
                    continue
                return value
            except ValueError:
                print("Invalid input. Please enter a number. Try again.")

    # helper function for categorical input with menu
    def get_categorical_input(prompt, options, default):
        print(f"{prompt:<35} (default: {default})")
        for i, option in enumerate(options, 1):
            print(f"  {i}. {option}")
        while True:
            try:
                user_input = input("Enter number or name: ").strip()
                if user_input == "":
                    return default
                if user_input.isdigit():
                    idx = int(user_input) - 1
                    if 0 <= idx < len(options):
                        return options[idx]
                    else:
                        print(f"Number must be between 1 and {len(options)}. Try again.")
                elif user_input.lower() in options:
                    return user_input.lower()
                else:
                    print("Invalid input. Enter a valid number or name. Try again.")
            except ValueError:
                print("Invalid input. Try again.")

    # collect inputs
    features['X'] = get_numeric_input("X (spatial coordinate, 1-9)", defaults['X'], 1, 9)
    features['Y'] = get_numeric_input("Y (spatial coordinate, 2-9)", defaults['Y'], 2, 9)
    features['month'] = get_categorical_input("Month", valid_months, 'aug')
    features['day'] = get_categorical_input("Day", valid_days, 'sun')
    features['FFMC'] = get_numeric_input("FFMC index (18.7-96.2)", defaults['FFMC'], 18.7, 96.2)
    features['DMC'] = get_numeric_input("DMC index (1.1-291.3)", defaults['DMC'], 1.1, 291.3)
    features['DC'] = get_numeric_input("DC index (7.9-860.6)", defaults['DC'], 7.9, 860.6)
    features['ISI'] = get_numeric_input("ISI index (0.0-56.1)", defaults['ISI'], 0.0, 56.1)
    features['temp'] = get_numeric_input("Temperature (°C, 2.2-33.3)", defaults['temp'], 2.2, 33.3)
    features['RH'] = get_numeric_input("Relative Humidity (%, 15-100)", defaults['RH'], 15, 100)
    features['wind'] = get_numeric_input("Wind (km/h, 0.4-9.4)", defaults['wind'], 0.4, 9.4)
    features['rain'] = get_numeric_input("Rainfall (mm, 0.0-6.4)", defaults['rain'], 0.0, 6.4)

    return pd.DataFrame([features])

# prediction loop
while True:
    
    user_input_df = get_user_input()

    # encode categorical features
    encoded_input = encoder.transform(user_input_df[categorical_cols])
    encoded_input_df = pd.DataFrame(encoded_input, columns=encoder.get_feature_names_out())

    # combine numerical and encoded categorical features
    numerical_input = user_input_df.drop(columns=categorical_cols).reset_index(drop=True)
    input_combined = pd.concat([numerical_input, encoded_input_df], axis=1)

    # reindex to match training columns
    input_combined = input_combined.reindex(columns=training_columns, fill_value=0)

    # scale the input
    scaled_input = scaler.transform(input_combined)

    predicted_area = rf_regressor.predict(scaled_input)[0]
    predicted_class = fire_size_class(predicted_area)

    # display prediction
    print("\n===== PREDICTION RESULTS =====")
    print(f"{'Fire Intensity Class':<25}: **{predicted_class.upper()}**")
    print(f"{'Estimated Burned Area':<25}: {predicted_area:.2f} ha")
    print("----------------------------")

    # asks user to continue or quit program
    while True:
        choice = input("\nWould you like to make another prediction? (c to continue, q to quit): ").strip().lower()
        if choice in ['c', 'q']:
            break
        print("Invalid choice. Please enter 'c' to continue or 'q' to quit.")
    if choice == 'q':
        print("\n===== PROGRAM ENDED =====")
        break