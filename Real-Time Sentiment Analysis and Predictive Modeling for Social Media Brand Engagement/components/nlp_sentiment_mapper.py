from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

nltk.download("vader_lexicon")

def map_sentiment(df):
    sia = SentimentIntensityAnalyzer()
    sentiments = []
    for text in df["text"]:
        score = sia.polarity_scores(str(text))["compound"]
        if score >= 0.05:
            sentiments.append("positive")
        elif score <= -0.05:
            sentiments.append("negative")
        else:
            sentiments.append("neutral")
    df["mapped_sentiment"] = sentiments
    return df
