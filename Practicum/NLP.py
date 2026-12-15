"""Fit a sentiment classifier with a training-only bag of words."""

import re

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


def clean_reviews(reviews):
    from nltk.corpus import stopwords
    from nltk.stem.porter import PorterStemmer

    ignored = set(stopwords.words('english')) - {'no', 'nor', 'not'}
    stemmer = PorterStemmer()
    return [
        ' '.join(stemmer.stem(word) for word in re.findall('[a-z]+', text.lower()) if word not in ignored)
        for text in reviews
    ]


def vectorize(train, test):
    cv = CountVectorizer(max_features=1500)
    return cv.fit_transform(train).toarray(), cv.transform(test).toarray()


def main():
    dataset = pd.read_csv('Restaurant_Reviews.tsv', delimiter='\t', quoting=3)
    corpus = clean_reviews(dataset['Review'].fillna(''))
    y = dataset.iloc[:, -1].to_numpy()
    train, test, y_train, y_test = train_test_split(corpus, y, test_size=0.20, random_state=0)
    X_train, X_test = vectorize(train, test)
    classifier = GaussianNB().fit(X_train, y_train)
    y_pred = classifier.predict(X_test)
    print(confusion_matrix(y_test, y_pred))
    print("Accuracy:", accuracy_score(y_test, y_pred))


if __name__ == "__main__":
    main()
