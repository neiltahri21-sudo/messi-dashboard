import pandas as pd

# Charger le dataset Kaggle
goals = pd.read_csv("data/messi_goals.csv")

# Afficher les colonnes
print("Colonnes disponibles :")
print(goals.columns.tolist())
print()

# Afficher les valeurs uniques de 'season'
print("Valeurs uniques de 'season' :")
print(goals["season"].unique())
print()

# Afficher les valeurs uniques de 'competition'
print("Valeurs uniques de 'competition' :")
print(goals["competition"].unique())
print()

# Afficher un aperçu des 10 premières lignes
print("Aperçu des données :")
print(goals.head(10).to_string())