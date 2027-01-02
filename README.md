# Esports War Feed

Il progetto include il feed Discord delle guerre esports TH19, la ricerca di basi,
la biblioteca di Bastion e l'archivio degli attacchi. I workflow hanno code e archivi distinti.

| Workflow | Dati e funzione |
|---|---|
| Esports War Feed | Legge RSS e YouTube Data API v3. Conserva la coda Discord e i video inviati in `state.json`. |
| Cerca Base | Indicizza immagini di YouTube, Telegram e basi aggiunte. Salva `base_index` e `yt_catalog`. |
| Bastion Base Library | Dopo Cerca Base su `main` produce l'artefatto cifrato `bastion-bases`. |
| War Video Archive, Find Attacks e Army Stats | In pausa. Usano soltanto l’archivio video `attack_index`. |

Per aggiornare un'installazione esistente, applicare le modifiche a codice, configurazioni e workflow
insieme, inclusi `youtube_api.py`, `video_source.py` e `war_settings.py`. Conservare lo stato corrente, le basi aggiunte, le cache e la chiave
pubblica configurata. Non caricare file di chiavi private, cookie o file `.env` nel repository.

Esempio di messaggio:

```
🎥 Tribe Gaming vs Repotted | World Championship Finals 2026
📺 Clash of Clans · 🗓️ 22 novembre 2026 15:00
🏷️ world championship
https://www.youtube.com/watch?v=...      ← Discord mostra il player del video
```

---

## Configurazione (circa 10 minuti)

### 1. Crea il webhook su Discord
1. Sul tuo server: **Impostazioni canale** (ingranaggio accanto al canale) → **Integrazioni** → **Webhook** → **Nuovo webhook**.
2. Scegli il canale dove vuoi ricevere i video e dagli un nome (es. *Esports War Feed*).
3. Premi **Copia URL webhook**. Trattalo come una password: chi ce l'ha può scrivere nel canale.

> Se il canale è di tipo **Forum**, in `config.toml` metti `forum_mode = true`.

### 2. Metti il bot su GitHub
1. Crea un account su [github.com](https://github.com) se non ce l'hai.
2. **New repository** → nome a piacere (es. `esports-war-feed`) → **Public** → *Create repository*.
   *Public* significa minuti illimitati gratis; l'URL del webhook resta comunque segreto.
3. Estrai lo zip, apri la cartella `esports-war-feed`, poi su GitHub **Add file → Upload files**
   e trascina **tutto quello che c'è dentro**, compresa la cartella `.github`.
   - Su Mac la cartella `.github` è nascosta: nel Finder premi `Cmd + Shift + .` per vederla.
   - In alternativa: **Add file → Create new file**, nome `.github/workflows/esports-war-feed.yml`,
     e incolla il contenuto di quel file.

### 3. Aggiungi il segreto
**Settings → Secrets and variables → Actions → New repository secret**
- Nome: `DISCORD_WEBHOOK_URL`
- Valore: l'URL copiato al passo 1

### 4. Prima prova
1. Scheda **Actions** → a sinistra **Esports War Feed** → **Run workflow**.
2. Spunta *Invia solo un messaggio di prova* → **Run workflow**: nel canale deve comparire un messaggio di conferma.
3. Rilancialo senza spunta: pubblica gli elementi nuovi che superano il filtro entro `max_age_days`.

Da qui in poi parte da solo ogni 15 minuti.

---

## Facoltativo: ricerca su tutto YouTube

Senza chiave il bot legge solo i canali elencati in `config.toml`. Con una chiave gratuita
della YouTube Data API trova anche i video di canali che non conosci: cerca "TH19" ma anche le partite
di tornei che non lo scrivono nel titolo (es. "Angel vs TEAM FLEX 🏆 Zeus Cup"), in più lingue.
Per seguire automaticamente nuovi canali, imposta `auto_follow = true`. La configurazione fornita lo disattiva.

1. Vai su [console.cloud.google.com](https://console.cloud.google.com) e crea un progetto.
2. **API e servizi → Libreria** → cerca **YouTube Data API v3** → **Abilita**.
3. **Credenziali → Crea credenziali → Chiave API**. Conviene limitarla alla sola *YouTube Data API v3*.
4. Su GitHub aggiungi un secondo segreto: `YOUTUBE_API_KEY` = la chiave.

Google conta separatamente le pagine di `search.list` e le altre letture. I limiti
predefiniti per progetto sono 100 ricerche e 10.000 unità per le altre chiamate al giorno,
con reset a mezzanotte del Pacifico. Consulta [le quote di YouTube](https://developers.google.com/youtube/v3/determine_quota_cost).
I limiti locali sono `max_searches_per_day` e `daily_quota`. Il feed usa 90 pagine e 9.000 unità al massimo
per il ciclo ordinario. La configurazione Cerca Base prevede 90 pagine e 9.500 unità con un progetto separato.
Se la chiave coincide o manca `YOUTUBE_API_KEY_BASI`, Cerca Base limita il proprio consumo a 10 pagine e
950 unità. L'archivio attacchi consuma zero letture in pausa e fino a 48 al giorno quando è attivo.
Due chiavi diverse possono appartenere allo stesso progetto. In quel caso, ripartisci il totale disponibile
tra i due file TOML tenendo conto anche delle 48 letture. Le prove manuali con chiave consumano quota.

**Controllare cosa scarta:** il file `scartati.md` nel repository elenca i video scartati negli ultimi
7 giorni, con il motivo. Se ci vedi una war esports, aggiungi la parola che manca a `esports_keywords`.

## Consigliato: avvio puntuale dal Cloudflare Worker

GitHub avvia i workflow programmati con ritardi anche di molte ore (a volte 2–3 volte al giorno invece
che ogni 15 minuti). Il Worker dei comandi Discord può avviarli lui, puntuale:
Cloudflare → il tuo Worker → **Settings → Triggers → Cron Triggers → Add** → `*/15 * * * *`.
Il codice del Worker è esterno a questa cartella. Verifica le pianificazioni nella configurazione Cloudflare.

---

## Personalizzare (`config.toml`)

Puoi modificarlo direttamente su GitHub (apri il file → icona matita → *Commit changes*).

| Cosa vuoi fare | Dove |
|---|---|
| Seguire un altro canale | aggiungi un blocco `[[channels]]` con `handle = "@nomecanale"` |
| Ricevere tutto da un canale (es. VOD della tua squadra) | nel suo blocco: `forward_all = true` |
| Seguire una playlist di un torneo | blocco `[[playlists]]` con l'id dopo `list=` nell'URL |
| Riconoscere un nuovo torneo | aggiungi il nome a `esports_keywords` |
| Togliere un tipo di video | aggiungi una parola a `exclude_in_title` |
| Avvisare un ruolo | `mention = "<@&ID_DEL_RUOLO>"` (tasto destro sul ruolo → Copia ID, con la modalità sviluppatore attiva) |
| Recuperare più storico | alza `max_age_days` |

I canali predefiniti sono elencati nei blocchi `[[channels]]` di `config.toml`.

## Biblioteca di Bastion

Cerca Base richiede `DISCORD_BOT_TOKEN` e un canale in `cerca_base.toml`. Il segreto
`YOUTUBE_API_KEY_BASI` abilita la raccolta YouTube dedicata. L'esportatore usa la chiave
pubblica già presente in `.github/workflows/bastion-bases.yml`. La chiave privata resta
esclusivamente nel client Bastion. Per un'installazione indipendente usa la tua coppia di chiavi.

La ricostruzione settimanale o manuale usa una seconda copia dell'indice. Se resta incompleta o
scende sotto il 90% della dimensione precedente si continua a usare l'indice esistente.
Un catalogo assente o più piccolo rispetto ai conteggi salvati impedisce la pubblicazione.
Verifica il ripristino delle cache prima di avviare altre ricostruzioni. Conserva un ultimo
export valido separatamente dalle cache di Actions.

Il formato esterno resta `bastion-encrypted-1` e quello interno `bastion-base-feed-1`.
Le immagini con abbinamento incerto sono segnalate per la revisione. La presenza di un link
sintatticamente valido non garantisce che il gioco consenta ancora di copiare quella base.

## Pausa di Find Attacks e Army Stats

Il feed, `/findbase`, `/addbase`, Cerca Base e l’esportazione cifrata per Bastion continuano
a funzionare indipendentemente dall’archivio video. Le esclusioni in `cerca_attacchi.toml`
restano disponibili per gli eventuali reinvii del feed.

Gli orari di riserva dell’archivio e dei report sono commentati nei due workflow. Il Worker
esterno può ancora inviare richieste. Durante la pausa GitHub salta i job di indicizzazione,
diagnosi e pubblicazione prima di avviare un runner. Un comando Find Attacks già visibile
su Discord riceve un avviso di pausa, senza leggere immagini o ripristinare la cache.

| Funzione | In locale, in `cerca_attacchi.toml` | Su GitHub, variabili di Actions |
|---|---|---|
| Archivio video e Find Attacks | `[attacchi]` con `enabled = true` | `WAR_VIDEO_ENABLED=true` |
| Army Stats | Entrambe le sezioni `[attacchi]` e `[statistiche]` abilitate | Sia `WAR_VIDEO_ENABLED=true` sia `ARMY_STATS_ENABLED=true` |

Le variabili su GitHub sono facoltative. Se assenti, le funzioni restano in pausa anche con
un avvio manuale. Per riprendere, abilita solo le funzioni desiderate nell’ambiente indicato.
Per riattivare anche gli orari di riserva, ripristina `schedule` in `attack-index.yml` e,
se necessario, in `army-stats.yml`.

Il merge non modifica da solo il menu Discord. Il workflow manuale **Register Discord commands**
aggiorna i comandi delle basi. In pausa rimuove solo `/findattacks` e **Find attacks on this base**.
Dopo la riattivazione, lo stesso workflow li registra di nuovo. La pausa funziona anche senza eseguirlo.

**Storico degli attacchi.** Nessun file viene cancellato dalla sospensione. GitHub può rimuovere
la [cache di Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching#usage-limits-and-eviction-policy)
dopo sette giorni di inattività. Se lo storico è necessario, conservarne una copia prima della pausa.
L’archivio di Bastion usa `base_index` e `yt_catalog` e continua a essere aggiornato da Cerca Base.

## Prove senza segreti

Con Python 3.12, Node.js 24 e FFmpeg disponibili, da un ambiente virtuale esegui

```bash
python -m pip install opencv-python-headless numpy pillow "yt-dlp[default]"
python -m unittest discover -s tests -v
node --test tests/bastion.test.cjs
```

La suite usa archivi temporanei e chiavi generate per la prova. Il test di decodifica video
richiede anche ffprobe, altrimenti viene saltato. Il workflow di test gira sulle pull request che modificano codice, configurazioni, workflow o prove.
Per verificare i soli feed pubblici, esegui `python bot.py --dry-run -v` senza chiavi e senza `.env`.

### Diagnosi di War Video Archive dopo la riattivazione

La [Data API](https://developers.google.com/youtube/v3/docs/videos/list) fornisce metadati.
L'analisi delle basi e degli eserciti richiede anche i fotogrammi. La biblioteca delle basi
di Bastion usa un percorso separato.

- Con `WAR_VIDEO_ENABLED=true`, per la sola diagnosi del player apri **War Video Archive → Run workflow** e indica in
  `check_youtube` un ID pubblico di 11 caratteri. In locale, con Deno 2 disponibile, esegui
  `python video_source.py --check-youtube=VIDEO_ID`. Questa modalità esclude l'indicizzazione,
  le chiavi del bot, i cookie, le cache dell'archivio e il download del video. La lettura
  dei metadati non garantisce che l'analisi dei fotogrammi sia possibile.
- Con `check_youtube` vuoto parte il lavoro ordinario. Su `main`, se configurata,
  `YOUTUBE_API_KEY` abilita un controllo preliminare con una richiesta `videos.list`
  per esecuzione per un massimo di 50 ID. Rinvia le dirette, verifica la durata e recupera
  l'ora di inizio. Se la chiave manca o la chiamata fallisce, il controllo viene saltato.
- Le richieste al player di YouTube sono distanziate di almeno sei secondi. Il codice 3
  indica che l'accesso alla fonte è sospeso. Dopo un blocco di YouTube il bot salva la coda,
  elenca fino a 25 link nel riepilogo di Actions e sospende i tentativi su YouTube per almeno
  45, 90, 180 e infine 360 minuti in caso di blocchi consecutivi. Dopo la pausa ci riprova
  alla prima esecuzione utile. Le altre fonti possono proseguire.
- Con `redo`, gli attacchi esistenti vengono conservati se il player è bloccato o il nuovo
  file non fornisce un primo fotogramma. Le esclusioni configurate continuano ad avere effetto.
  Usa solo contenuti autorizzati. Non pubblicare cookie o indirizzi temporanei del player.

---

## In alternativa: sul tuo PC

Per il solo feed servono Python 3.11 o successivo e i file del progetto. Su Windows può servire il pacchetto `tzdata`.

```bash
cp .env.example .env        # su Windows: copy .env.example .env
# apri .env e incolla l'URL del webhook
python bot.py --test        # messaggio di prova
python bot.py --dry-run -v  # mostra cosa pubblicherebbe e perché scarta il resto
python bot.py --loop 15     # resta acceso e controlla ogni 15 minuti
```

Funziona solo finché il PC è acceso e connesso a internet.

---

## Limiti da sapere

- **La modalità Esports non si vede dai dati di YouTube.** Il bot la riconosce da titolo, descrizione,
  tag e canale. I tornei ufficiali (Worlds, Monthly, LCQ, Town Hall Cup) si giocano tutti in modalità Esports,
  quindi sono coperti; per tornei della community con nomi particolari aggiungi il nome a `esports_keywords`.
- I feed di YouTube mostrano gli ultimi 15 video per canale: con un controllo ogni 15 minuti non è un problema.
- GitHub a volte avvia i controlli programmati con ore di ritardo: usa il Cron Trigger del Worker (sopra).
- Le VOD solo su Twitch non sono coperte.
- Se un repository pubblico resta 60 giorni senza attività, GitHub sospende i controlli programmati.
  Il bot aggiorna `state.json` almeno una volta a settimana per evitarlo; se succede comunque,
  basta riattivarlo dalla scheda **Actions**.

## Problemi comuni

| Messaggio nel log (Actions → ultimo run) | Soluzione |
|---|---|
| `Manca DISCORD_WEBHOOK_URL` | controlla il nome del segreto, deve essere identico |
| `Discord HTTP 404` | il webhook è stato eliminato: creane uno nuovo e aggiorna il segreto |
| `il canale è un Forum` | metti `forum_mode = true` |
| `quota giornaliera esaurita` | riduci `queries` o alza `every_hours` |
| `Canale '...': non trovo l'ID` | controlla l'handle oppure metti direttamente `id = "UC..."` |
| errore `git push` / permessi | Settings → Actions → General → Workflow permissions → *Read and write* |

Se `state.json` è illeggibile, ripristina una copia valida. Cancellarlo può provocare invii duplicati e interrompere la coda degli attacchi.
