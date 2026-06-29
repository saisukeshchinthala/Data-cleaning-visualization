import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("netflix_titles.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())

df.drop_duplicates(inplace=True)
df["director"]=df["director"].fillna("Unknown")
df["cast"]=df["cast"].fillna("Not Available")
df["country"]=df["country"].fillna(df["country"].mode()[0])
df["rating"]=df["rating"].fillna(df["rating"].mode()[0])
df["date_added"]=pd.to_datetime(df["date_added"].fillna(df["date_added"].mode()[0]))
df["Added Year"]=df["date_added"].dt.year
df["Added Month"]=df["date_added"].dt.month_name()
df.to_csv("cleaned_netflix.csv",index=False)

sns.countplot(x="type",data=df)
plt.title("Movies vs TV Shows")
plt.savefig("movies_vs_tvshows.png")
plt.clf()

df["country"].value_counts().head(10).plot(kind="bar")
plt.title("Top 10 Countries")
plt.tight_layout()
plt.savefig("top_countries.png")
plt.clf()

sns.countplot(y="rating",data=df,order=df["rating"].value_counts().index)
plt.tight_layout()
plt.savefig("ratings.png")
plt.clf()

sns.histplot(df["release_year"],bins=30)
plt.title("Release Year")
plt.savefig("release_year.png")
plt.clf()

num=df.select_dtypes(include=np.number)
sns.heatmap(num.corr(),annot=True,cmap="coolwarm")
plt.savefig("heatmap.png")
print("Project completed.")
