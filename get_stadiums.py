import pandas as pd

goals = pd.read_csv("data/messi_goals.csv")

# Filtrer sur la saison 2012-13
goals_2012_13 = goals[goals["season"] == "2012-13"].copy()

print(f"Nombre de buts en 2012-13 : {len(goals_2012_13)}")

# Compter les buts par adversaire, compétition et venue
goals_by_opponent = goals_2012_13.groupby(
    ["opponent", "competition", "venue"]
).size().reset_index(name="goals_count")

goals_by_opponent = goals_by_opponent.sort_values("goals_count", ascending=False)

print("\nButs par adversaire, compétition et venue :")
print(goals_by_opponent.to_string())

# Sauvegarder
goals_by_opponent.to_csv("data/messi_goals_2012_13.csv", index=False)
print("\nFichier sauvegardé : data/messi_goals_2012_13.csv")
import pandas as pd

# Charger le dataset Kaggle
goals = pd.read_csv("data/messi_goals.csv")

# Filtrer sur la saison 2012-13
goals_2012_13 = goals[goals["season"] == "2012-13"].copy()

# Compter les passes décisives de Messi
# La colonne 'assist_player' contient le nom du passeur
messi_assists = goals_2012_13[goals_2012_13["assist_player"] == "Lionel Andrés Messi Cuccittini"]

print(f"Passes décisives de Messi en 2012/2013 : {len(messi_assists)}")

# Compter les passes décisives par adversaire
assists_by_opponent = messi_assists.groupby("opponent").size().reset_index(name="assists_count")
assists_by_opponent = assists_by_opponent.sort_values("assists_count", ascending=False)

print("\nPasses décisives par adversaire :")
print(assists_by_opponent.to_string())

# Sauvegarder
assists_by_opponent.to_csv("data/messi_assists_2012_13.csv", index=False)
print("\nFichier sauvegardé : data/messi_assists_2012_13.csv")
import pandas as pd

# Charger les données StatsBomb (shots)
shots = pd.read_csv("data/statsbomb_shots.csv")

# Vérifier les colonnes disponibles
print(shots.columns.tolist())