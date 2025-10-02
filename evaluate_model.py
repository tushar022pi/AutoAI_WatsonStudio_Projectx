from sklearn.metrics import accuracy_score, classification_report
from train_model import model
from data_preprocessing import load_and_split_data

X_train, X_test, y_train, y_test = load_and_split_data('../data/sample_dataset.csv')

y_pred = model.predict(X_test)

print('Accuracy:', accuracy_score(y_test, y_pred))
print('Classification Report:\n', classification_report(y_test, y_pred))
