from statsbombpy import sb
import pandas as pd

print("Récupération des matchs de la Liga 2012/2013...")
matches = sb.matches(competition_id=11, season_id=1)

# Filtrer les matchs de Barcelone
barca_matches = matches[
    (matches['home_team'] == 'Barcelona') | 
    (matches['away_team'] == 'Barcelona')
]

print(f"Nombre de matchs du Barça : {len(barca_matches)}")

all_assists = []

for match_id in barca_matches['match_id']:
    try:
        events = sb.events(match_id=match_id)
        
        # Chercher les passes décisives de Messi
        messi_assists = events[
            (events['type'] == 'Pass') &
            (events['player'] == 'Lionel Andrés Messi Cuccittini') &
            (events['pass_goal_assist'] == True)
        ]
        
        if len(messi_assists) > 0:
            all_assists.append(messi_assists)
            print(f"Match {match_id} : {len(messi_assists)} assists")
    except Exception as e:
        pass

if all_assists:
    assists_df = pd.concat(all_assists, ignore_index=True)
    print(f"\nTotal passes décisives de Messi : {len(assists_df)}")
    
    # Sauvegarder
    assists_df.to_csv("data/messi_assists_statsbomb.csv", index=False)
    print("Fichier sauvegardé : data/messi_assists_statsbomb.csv")
else:
    print("Aucune passe décisive trouvée.")