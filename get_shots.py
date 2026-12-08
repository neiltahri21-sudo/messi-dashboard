from statsbombpy import sb
import pandas as pd
import os

# 1. Créer le dossier data s'il n'existe pas
os.makedirs("data", exist_ok=True)

# 2. Récupérer les matchs de la Liga 2012/2013
# (11 = ID de la Liga, 1 = ID de la saison 2012/2013)
matches = sb.matches(competition_id=11, season_id=1)

# 3. Filtrer les matchs de Barcelone
barca_matches = matches[
    (matches['home_team'] == 'Barcelona') | 
    (matches['away_team'] == 'Barcelona')
]

print(f"Nombre de matchs du Barça trouvés : {len(barca_matches)}")

# 4. Boucler sur chaque match pour récupérer les tirs de Messi
all_shots = []

for match_id in barca_matches['match_id']:
    try:
        events = sb.events(match_id=match_id)
        messi_shots = events[
            (events['type'] == 'Shot') & 
            (events['player'] == 'Lionel Andrés Messi Cuccittini')
        ]
        if len(messi_shots) > 0:
            all_shots.append(messi_shots)
    except Exception as e:
        print(f"Erreur avec le match {match_id}: {e}")

# 5. Concaténer tous les tirs
if len(all_shots) > 0:
    shots_df = pd.concat(all_shots, ignore_index=True)
    
    # 6. Garder les colonnes utiles (on garde tout pour l'instant)
    shots_df.to_csv("data/statsbomb_shots.csv", index=False)
    print(f"Fichier créé avec {len(shots_df)} tirs de Messi.")
else:
    print("Aucun tir trouvé. Vérifie les IDs de compétition et saison.")
    import pandas as pd

goals = pd.read_csv("data/messi_goals.csv")

# Filtrer sur 2012-13
goals_2012_13 = goals[goals["season"] == "2012-13"].copy()

# Compter les passes décisives de Messi (quand assist_player == Messi)
messi_assists = goals_2012_13[goals_2012_13["assist_player"] == "Lionel Andrés Messi Cuccittini"]

print(f"Passes décisives de Messi en 2012/2013 : {len(messi_assists)}")

# Compter les passes décisives par adversaire
assists_by_opponent = messi_assists.groupby("opponent").size().reset_index(name="assists_count")
assists_by_opponent = assists_by_opponent.sort_values("assists_count", ascending=False)

print(assists_by_opponent.to_string())

# Sauvegarder
assists_by_opponent.to_csv("data/messi_assists_2012_13.csv", index=False)
print("Fichier sauvegardé : data/messi_assists_2012_13.csv")