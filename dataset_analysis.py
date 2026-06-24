import pandas as pd

df = pd.read_csv(
    "dataset/KDDTrain+.txt",
    header=None
)

print(df.head())
print(df.shape)
print(df.iloc[:, -2].unique())
print(df.isnull().sum())