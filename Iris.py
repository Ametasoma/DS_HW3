import pandas as pd

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
column_names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]

iris_df = pd.read_csv(url, header=None, names=column_names)

print(" :")
print(iris_df.head(), "\n")



avg_sepal_length = iris_df.groupby("class")["sepal_length"].mean()
print("Середня довжина чашолистика для кожного виду:")
print(avg_sepal_length, "\n")


max_petal_width_setosa = iris_df[iris_df["class"] == "Iris-setosa"]["petal_width"].max()
print("Максимальна ширина пелюстки (petal width) для I. setosa:", max_petal_width_setosa, "\n")


print("Описова статистика довжини пелюстки (petal length):")
print(iris_df["petal_length"].describe(), "\n")





versicolor_df = iris_df[iris_df["class"] == "Iris-versicolor"]
print("Дані лише для I. versicolor:")
print(versicolor_df.head(), "\n")

# 2.2 Іриси з petal_length > 5.0
long_petal_df = iris_df[iris_df["petal_length"] > 5.0]
print("Іриси з довжиною пелюстки > 5.0:")
print(long_petal_df.head(), "\n")



avg_petal_width = iris_df.groupby("class")["petal_width"].mean()
print("Середня ширина пелюстки для кожного виду:")
print(avg_petal_width, "\n")


min_sepal_length = iris_df.groupby("class")["sepal_length"].min()
print("Мінімальна довжина чашолистика для кожного виду:")
print(min_sepal_length, "\n")


mean_petal_length = iris_df["petal_length"].mean()
count_above_mean = iris_df[iris_df["petal_length"] > mean_petal_length].groupby("class").size()
print("Кількість ірисів кожного виду з petal_length більше середнього:", mean_petal_length)
print(count_above_mean, "\n")