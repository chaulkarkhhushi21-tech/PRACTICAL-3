from sklearn.datasets import load_iris
import pandas as pd
import os

# ensure folder exists
os.makedirs("data", exist_ok=True)

iris = load_iris(as_frame=True)
df = iris.frame
df.to_csv("data/iris_v1.csv", index=False)

print("Dataset version 1 created")