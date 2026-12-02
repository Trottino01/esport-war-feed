# ═══════════════════════════════════════════════════════════════════
#  Cerca Attacchi — configurazione
#  Trova nei video delle guerre i momenti in cui compare una base (/findattacks).
# ═══════════════════════════════════════════════════════════════════

[attacchi]
enabled = true

# Analizza i video pubblicati dal bot delle guerre (esports, TH19).
from_war_feed = true

# Video in più da analizzare (YouTube o VOD di Twitch), uno per riga:
extra_videos = [
  # "https://www.youtube.com/watch?v=XXXXXXXXXXX",
  # "https://www.twitch.tv/videos/1234567890",
]

# Solo le guerre di questo municipio. Se il titolo (o, se il titolo non lo dice, la descrizione)
# indica un altro municipio, es. "AYUNTAMIENTO 18" o "TH18", il video viene saltato.
town_hall = 19

# Video da NON analizzare, anche se il bot delle guerre li ha pubblicati (link o ID, uno per riga).
# Se erano già nell'archivio, i loro attacchi vengono tolti.
exclude_videos = [
  # "https://www.youtube.com/watch?v=XXXXXXXXXXX",
  # pubblicati per sbaglio dal feed il 02/12 (prima della correzione del filtro): non sono war esports
  "https://www.youtube.com/watch?v=Ab4GbjU8WaA",   # $50 Mini Torneo Th19 (shioN WU CoC)
  "https://www.youtube.com/watch?v=CGpGsTgSKps",   # Free GoldPass Tournament JOIN NOW (GameLok)
  "https://www.youtube.com/watch?v=jr_pm-WwYrY",   # JAI NEPAL VS ?? clan war (TEAM JN)
  "https://www.youtube.com/watch?v=hPWMWok0Bo8",   # 1VS1 subscriber tournament (elcuevas02)
  "https://www.youtube.com/watch?v=bTN1-AyPV7M",   # Masfight Cambodia, kickboxing (Salz Gaming)
  "https://www.youtube.com/watch?v=qFtxH3RvfPE",   # analisi di 3 attacchi, non una partita (PsyDuke)
  "https://www.youtube.com/watch?v=8Dw_szyBW6Q",   # Grand Challenge League, discussione (RAHUL PLAYZ)
]

# Parole che nel TITOLO indicano che non è una guerra (allenamenti, leghe...).
# Non contano se il titolo dice anche "vs", "war", "guerra", "scrim", "試合"...
# Se togli il # e scrivi la tua lista, sostituisce quella predefinita, che è:
# not_war_words = ["practice", "práctica", "practica", "pratica", "entrenamiento", "allenamento", "training",
#                  "treino", "entraînement", "entrainement", "тренировка", "練習", "연습", "antrenman", "latihan",
#                  "friendly challenge", "desafío amistoso", "desafio amistoso", "sfida amichevole", "défi amical",
#                  "legend league", "legends league", "liga de leyendas", "lega leggende", "ranked", "trophy push"]

step_seconds      = 15     # ogni quanti secondi guardare un fotogramma (più basso = più preciso ma più lento)
max_video_minutes = 480    # salta i video più lunghi di 8 ore
keep_days         = 180    # i video più vecchi escono dall'archivio

# Nota su YT_COOKIES (facoltativo).
# Se nel log compare spesso "YouTube chiede di confermare di non essere un bot",
# YouTube sta bloccando i server di GitHub. Si può aggiungere il secret
# YT_COOKIES con i cookie (formato "Netscape") di un account YouTube
# SECONDARIO, non quello principale: usarlo per un bot può portare a blocchi.

# ═══════════════════════════════════════════════════════════════════
#  Statistiche degli eserciti (tabella generale su Discord)
#  Per ogni attacco di guerra in diretta il bot legge le carte della barra
#  delle truppe all'inizio e la percentuale/stelle alla fine.
# ═══════════════════════════════════════════════════════════════════
[statistiche]
enabled     = true
channel_id  = "1576332159814336612"   # canale dove arriva la tabella (il bot deve poter scrivere e allegare file)
days        = 30                      # attacchi degli ultimi N giorni
min_attacks = 3                       # un esercito entra in tabella se è stato usato almeno N volte
max_rows    = 10                      # eserciti mostrati al massimo

# Come si raggruppano gli attacchi nella tabella. Ogni differenza tra due eserciti vale dei punti:
# da 1 punto in su sono eserciti diversi.
[statistiche.raggruppamento]
modo             = "principali"  # "principali": contano solo eroi e truppe principali (incantesimi, truppe
                                 # piccole, assedio e animali possono cambiare); "esercito": conta tutto
quota_principale = 0.12   # truppa principale = occupa almeno il 12% dello spazio delle truppe
principali       = 0.35   # 1 punto quando cambia il 35% dello spazio tra le truppe principali
eroi             = 0.8    # punti per ogni eroe diverso (due eroi scambiati = 1,6)
equipaggiamento  = 1.0    # punti per ogni equipaggiamento diverso (1 = sempre eserciti diversi)
# Solo con modo = "esercito":
truppe          = 0.10   # 1 punto quando cambia il 10% dello spazio delle truppe
incantesimi     = 0.25   # 1 punto quando cambia un quarto dello spazio degli incantesimi
assedio         = 0.6    # punti per una macchina d'assedio diversa
animali         = 0.3    # punti per ogni animale diverso

# Quanto conta una truppa, un incantesimo, un animale o un equipaggiamento rispetto al normale (1):
# 2 = il doppio, 0.5 = la metà, 0 = non conta. Togli il # davanti per usarli. Esempi:
[statistiche.raggruppamento.peso]
# "Wall Breaker" = 0.5
# "Healer" = 2
# "Spiky Ball" = 0.5

# Spazio nell'esercito di una truppa o di un incantesimo, se quello del bot è sbagliato (nuove truppe):
[statistiche.raggruppamento.spazio]
# "Hog Rider Squad" = 30
