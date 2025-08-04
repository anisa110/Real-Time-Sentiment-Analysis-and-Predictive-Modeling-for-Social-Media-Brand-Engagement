import pandas as pd
import re

def extract_emotion(text):
    # Basic emotion word detection (extendable with NLP lexicons)
    emotions = {
        "happy": ["happy", "glad", "joy", "pleased", "excited"],
        "sad": ["sad", "unhappy", "depressed", "down"],
        "angry": ["angry", "mad", "furious", "rage"],
        "surprise": ["surprise", "shocked", "amazed"],
    }
    found = []
    text = text.lower()
    for emotion, keywords in emotions.items():
        for word in keywords:
            if word in text:
                found.append(emotion)
                break
    return found[0] if found else "neutral"

def extract_features(df):
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    df["hashtag_count"] = df["hashtags"].apply(len)
    df["emotion"] = df["text"].apply(extract_emotion)
    df["engagement"] = df["likes"] + df["retweets"]
    return df
