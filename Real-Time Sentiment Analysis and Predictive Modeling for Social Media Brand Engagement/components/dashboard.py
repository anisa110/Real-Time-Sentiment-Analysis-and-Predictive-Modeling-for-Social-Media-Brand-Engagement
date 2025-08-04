import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def launch_dashboard():
    df = pd.read_csv("data/collected_data.csv")

    sns.set(style="whitegrid")
    plt.figure(figsize=(10, 6))
    sns.countplot(x="mapped_sentiment", data=df)
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Tweet Count")
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.boxplot(x="emotion", y="engagement", data=df)
    plt.title("Engagement by Emotion")
    plt.xticks(rotation=45)
    plt.show()
