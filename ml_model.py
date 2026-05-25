import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ===================================
# LOAD DATASET
# ===================================

df = pd.read_csv("data/cleaned_amazon_delivery.csv")

# ===================================
# FEATURE ENGINEERING
# ===================================

df['Distance'] = (
    (df['Store_Latitude'] - df['Drop_Latitude']) ** 2 +
    (df['Store_Longitude'] - df['Drop_Longitude']) ** 2
) ** 0.5

# ===================================
# SELECT FEATURES
# ===================================

features = [
    'Agent_Age',
    'Agent_Rating',
    'Weather',
    'Traffic',
    'Vehicle',
    'Area',
    'Distance'
]

X = df[features].copy()
y = df['Delayed'].copy()

# ===================================
# CATEGORICAL COLUMNS
# ===================================

categorical_cols = [
    'Weather',
    'Traffic',
    'Vehicle',
    'Area'
]

# ===================================
# PREPROCESSING
# ===================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            'cat',
            OneHotEncoder(
                handle_unknown='ignore',
                sparse_output=False
            ),
            categorical_cols
        )
    ],
    remainder='passthrough'
)

# ===================================
# TRAIN TEST SPLIT
# ===================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===================================
# APPLY PREPROCESSING
# ===================================

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# ===================================
# RANDOM FOREST MODEL
# ===================================

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)

rf_model.fit(X_train_processed, y_train)

rf_pred = rf_model.predict(X_test_processed)

# ===================================
# RESULTS
# ===================================

print("\n===================================")
print(" RANDOM FOREST RESULTS ")
print("===================================")

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

print(f"\nAccuracy: {rf_accuracy:.4f}")
print(f"F1 Score: {rf_f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# ===================================
# CONFUSION MATRIX
# ===================================

cm = confusion_matrix(y_test, rf_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Random Forest Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

# ===================================
# FEATURE IMPORTANCE
# ===================================

feature_names = list(
    preprocessor.named_transformers_['cat']
    .get_feature_names_out(categorical_cols)
)

feature_names += [
    'Agent_Age',
    'Agent_Rating',
    'Distance'
]

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

print("\nTop 10 Feature Importance:")
print(importance_df.head(10))

# ===================================
# FEATURE IMPORTANCE GRAPH
# ===================================

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df.head(10)
)

plt.title("Top 10 Important Features")
plt.savefig("feature_importance.png")
plt.close()

# ===================================
# XGBOOST MODEL
# ===================================

if XGBOOST_AVAILABLE:

    xgb_model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        random_state=42,
        eval_metric='logloss'
    )

    xgb_model.fit(X_train_processed, y_train)

    xgb_pred = xgb_model.predict(X_test_processed)

    print("\n===================================")
    print(" XGBOOST RESULTS ")
    print("===================================")

    xgb_accuracy = accuracy_score(y_test, xgb_pred)
    xgb_f1 = f1_score(y_test, xgb_pred)

    print(f"\nAccuracy: {xgb_accuracy:.4f}")
    print(f"F1 Score: {xgb_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, xgb_pred))

# ===================================
# BUSINESS INSIGHTS
# ===================================

print("\n===================================")
print(" BUSINESS INSIGHTS ")
print("===================================")

top_feature = importance_df.iloc[0]['Feature']

print(f"\nMost Important Delay Factor: {top_feature}")

avg_delay = df[df['Delayed'] == 1]['Delivery_Time'].mean()

print(
    f"\nAverage Delayed Delivery Time: "
    f"{avg_delay:.2f} minutes"
)

# ===================================
# EXPORT DATASET
# ===================================

df.to_csv("data/final_dashboard_data.csv", index=False)

print("\nFinal dashboard dataset exported successfully!")

# ===================================
# SAVE MODEL & PREPROCESSOR
# ===================================

joblib.dump(rf_model, 'model.pkl')
joblib.dump(preprocessor, 'preprocessor.pkl')

print("\nModel and preprocessor saved successfully!")

print("\nML Project Completed Successfully!")