from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_and_split_data
import joblib

X_train, X_test, y_train, y_test = load_and_split_data('../data/sample_dataset.csv')

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'rf_model.pkl')
print('Model trained and saved')
