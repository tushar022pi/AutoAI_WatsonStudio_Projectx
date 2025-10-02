import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data(filepath):
    df = pd.read_csv(filepath)
    X = df.drop('target', axis=1)
    y = df['target']
    return train_test_split(X, y, test_size=0.2, random_state=42)

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_and_split_data('../data/sample_dataset.csv')
    print('Data split completed')
