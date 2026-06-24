import pickle

with open("model/random_forest_model.pkl", "rb") as file:
    model = pickle.load(file)

print("Model Loaded Successfully!")
print(model)