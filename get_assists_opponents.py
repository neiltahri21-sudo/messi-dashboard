from statsbombpy import sb
import pandas as pd

print("Récupération des matchs de la Liga 2012/2013...")
matches = sb.matches(competition_id=11, season_id=1)

# Filtrer les matchs de Barcelone
barca_matches = matches[
    (matches['home_team'] == 'Barcelona') | 
    (matches['away_team'] == 'Barcelona')
]

# Créer un dictionnaire match_id -> opponent
match_opponent = {}
for _, row in barca_matches.iterrows():
    if row['home_team'] == 'Barcelona':
        match_opponent[row['match_id']] = row['away_team']
    else:
        match_opponent[row['match_id']] = row['home_team']

print(f"Nombre de matchs du Barça : {len(barca_matches)}")

# Charger les assists StatsBomb
assists_df = pd.read_csv("data/messi_assists_statsbomb.csv")
print(f"Passes décisives de Messi : {len(assists_df)}")

# Ajouter la colonne 'opponent'
assists_df['opponent'] = assists_df['match_id'].map(match_opponent)

# Compter les assists par adversaire
assists_by_opponent = assists_df.groupby('opponent').size().reset_index(name='assists_count')
assists_by_opponent = assists_by_opponent.sort_values('assists_count', ascending=False)

print("\nPasses décisives par adversaire :")
print(assists_by_opponent.to_string())

# Sauvegarder
assists_by_opponent.to_csv("data/messi_assists_2012_13.csv", index=False)
print("\nFichier sauvegardé : data/messi_assists_2012_13.csv")
