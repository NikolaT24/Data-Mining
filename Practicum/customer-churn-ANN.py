"""Train on the bank's ten customer features and predict from raw fields."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor():
    encode = ColumnTransformer(
        [('encoder', OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1, 2])],
        remainder="passthrough",
    )
    return make_pipeline(encode, StandardScaler())


def main():
    import tensorflow as tf

    dataset = pd.read_csv('Churn_Modelling.csv')
    X = dataset.iloc[:, 3:-1].to_numpy()
    y = dataset.iloc[:, -1].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    processor = make_preprocessor()
    X_train = processor.fit_transform(X_train)
    X_test = processor.transform(X_test)

    tf.keras.utils.set_random_seed(42)
    ann = tf.keras.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(6, activation='relu'),
        tf.keras.layers.Dense(6, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid'),
    ])
    ann.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    ann.fit(X_train, y_train, batch_size=32, epochs=100)
    y_pred = ann.predict(X_test).ravel() > 0.5
    print(confusion_matrix(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))

    customer = [[600, 'France', 'Male', 40, 3, 60000, 2, 1, 1, 50000]]
    print(ann.predict(processor.transform(customer)) > 0.5)


if __name__ == "__main__":
    main()
