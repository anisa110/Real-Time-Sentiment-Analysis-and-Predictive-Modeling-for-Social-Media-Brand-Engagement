import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

def train_predictive_model(df):
    df = df.dropna(subset=["emotion", "mapped_sentiment"])

    X = df[["word_count", "hashtag_count", "engagement"]]
    le = LabelEncoder()
    y = le.fit_transform(df["mapped_sentiment"])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print("\n📊 Classification Report:")
    print(classification_report(y_test, preds, target_names=le.classes_))

    return model
