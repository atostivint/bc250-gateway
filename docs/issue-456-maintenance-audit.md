# Journal d'audit des maintenances / reveils / prises + `GET /admin/events` (ticket #456)

Etat : implemente dans `bc250-gateway`, **non deployee** (code + `pytest`
uniquement ; aucun appel a la prise ou a la gateway reelle, aucun
`/admin/wake` en prod). Origine : audit Gemini Neon du 02/01/2027,
finding F6 / ticket 5. Objectif : rendre verifiable la frontiere entre
reset materiel et coupure de prise (#359 §3.1/§8) en tracant de facon
persistante chaque fenetre de maintenance, reveil et coupure/remise de
prise, sans jamais journaliser de secret.

## Ou c'est branche

| Evenement | Point d'emission |
|---|---|
| `maintenance_on` | `PowerMixin.enable_maintenance()` (`power.py`), appele par `POST /admin/maintenance` avec l'acteur = nom du client admin |
| `maintenance_off` | `PowerMixin.disable_maintenance()` (relache explicite uniquement ; un no-op « deja off » n'ecrit rien) |
| `maintenance_expired` | `PowerMixin.maybe_expire_maintenance()` (TTL depasse, nature `result="expired"`) |
| `wake` | `PowerMixin.ensure_ready()` : une ligne par vraie sequence de reveil, `result="ok"/"failed"`, `model` si cible. Les retours « deja pret » (trafic inference sur carte eveillee) n'ecrivent rien |
| `plug_on` | `PowerMixin._power_on()` (commande `wake.command` = prise on), succes et echec |
| `plug_off` | `PowerMixin._power_off_plug()` (commande `plug_off_command`), succes et echec ; `reason` = `sleep` (extinction normale) ou `wake_cycle` (cyclage apres echecs de reveil). Sans `plug_off_command` configuree, aucune action n'a lieu donc aucun enregistrement |

Attribution de l'appelant : les endpoints admin (`/admin/wake`,
`/admin/sleep`) posent un `ContextVar` (`audit_log.audit_actor`) autour de
leur appel, donc les `wake`/`plug_*` declenches par un admin portent son
nom ; tout le reste (proxy inference, monitor, expiry) est journalise sous
`actor="system"`. Aucune signature publique n'a change pour cela (les
doubles de test `ensure_ready(model)` restent valides).

## Format de l'enregistrement

JSONL : un objet JSON par ligne, cles dans cet ordre, champs explicites
allow-listes (`utc`, `event`, `actor`, `reason`, `ttl_seconds`, `result`,
+ `model`/`detail` seulement quand ils sont pertinents) :

```json
{"utc":"2027-01-02T00:20:16.844392Z","event":"maintenance_on","actor":"admin-op","reason":"firmware upgrade","ttl_seconds":7200,"result":"ok"}
{"utc":"2027-01-02T00:20:16.852946Z","event":"plug_off","actor":"system","reason":"sleep","ttl_seconds":null,"result":"ok"}
```

- `utc` : horodatage UTC ISO-8601 suffixe `Z`.
- `actor` : nom d'affichage du client (`Client.name`, expose aussi par
  `/admin/status`) ou `system`. La cle n'est jamais lue (voir
  `audit_log.actor_label`) et l'en-tete `Authorization` n'est jamais
  journalise.
- `reason` : motif libre tronque (500 car.) ; sur `maintenance_off` par
  defaut le motif de la fenetre qui se ferme, un `reason` envoye avec
  `{"enabled": false}` prime.
- `ttl_seconds` : TTL de la fenetre pour les evenements maintenance
  (valeur passee a l'activation, ou span calcule a la fermeture/expiry),
  `null` sinon.
- `result` : `ok`, `failed`, ou `expired` (uniquement `maintenance_expired`).

## Secret hygiene (defense en profondeur)

1. L'acteur est un nom, jamais un credential.
2. Chaque champ texte est expurge des credentials configures par valeur
   exacte (`cfg.api_key` + cles `[[gateway.clients]]`, transmis a
   `AuditLog(secrets=...)` au demarrage) puis par patterns
   (`Bearer <token>`, `api_key=...`, UUID, hex >= 32 car.).
3. A la lecture, les enregistrements sont re-expurges avant reponse :
   une cle qui aurait atterri dans le fichier par un autre chemin ne
   ressort pas via l'endpoint.

Limite connue, preexistante et hors perimetre #456 : `POST
/admin/maintenance` et `/admin/status` renvoient le `reason` fourni par
l'appelant verbatim (a l'appelant authentifie qui l'a envoye). Ne jamais
mettre de secret dans un `reason` ; le journal, lui, l'expurge dans tous
les cas.

## Emplacement et rotation

Precedence : variable d'environnement `BC250_GATEWAY_AUDIT_LOG`, puis
`[audit] path`, puis `maintenance-audit.jsonl` dans le dossier d'etat
existant (a cote de `models_cache`, defaut `/var/lib/bc250-gateway/`).
Section `[audit]` (`config.py`, `config.example.toml`) :

```toml
[audit]
enabled = true                  # defaut true ; false = aucun append (lecture conservee)
# path = "/var/lib/bc250-gateway/maintenance-audit.jsonl"
# max_bytes = 1000000           # bascule avant depassement
# max_lines = 10000             # bascule avant depassement
# backups = 2                   # archives conservees : .1 = plus recente, .2 = precedente
```

Rotation : avant chaque append, si octets ou lignes franchissent le seuil,
le fichier courant devient `.1`, l'ancien `.1` devient `.2`, etc. (les
plus anciennes archives sont ecrasees). Ecritures proteges par un lock
thread, une seule ligne par `write()` + `flush()`/`fsync` best-effort.
Fail-open partout : un journal inutilisable (dossier en echec, disque
plein) logge un WARNING sans le contenu et n'est jamais bloquant pour le
reveil, la maintenance ou l'inference. Le fichier n'est cree qu'au premier
evenement (un `Gateway` fraichement demarre ne touche rien).

## Endpoint `GET /admin/events?limit=100`

- Authentification : **la meme porte que `GET /admin/status`** — meme
  resolution de client (`caller()`), `401 {"error":"unauthorized"}` sans
  credential valide (quand une auth est configuree) avant toute lecture du
  journal. Comme `/admin/status`, tout client authentifie (y compris
  basse priorite) peut lire ; les mutations admin restent reservees aux
  cles hautes priorite. Sans aucune credential configuree, le mode
  anonyme historique s'applique, comme pour `/admin/status`.
- Parametre `limit` : defaut `100`, borne a `1..1000` par clamping
  (`0`/negatif -> 1, `>1000` -> 1000), valeur non entiere -> `400`.
- Reponse `200` :

```json
{"events":[ {"utc":"...","event":"maintenance_off","actor":"admin-op","reason":"done","ttl_seconds":700,"result":"ok"} ],
 "count":1,"limit":100}
```

Ordre : **plus recents d'abord** (chronologie inverse, fichiers archives
puis courant relus dans l'ordre, lignes corrompues ignorees). Un journal
absent ou corrompu donne `events: []` / les lignes valides, jamais un 500.
Table des endpoints du README mise a jour.

Note client : `.orchestrator/bc250-admin.py` (hors depot gateway, non
modifie ici) journalise deja ses propres actions locales dans un
`maintenance-audit.jsonl` cote orchestrateur avec les memes noms de champs
(`utc/event/actor/reason/ttl_seconds/result`) mais des evenements
`maint_on/maint_off` locaux. Les deux fichiers sont independants ; cote
gateway les evenements sont `maintenance_on`/`maintenance_off` (+
`maintenance_expired`, `wake`, `plug_on`, `plug_off`). Un futur helper
`events` dans le client admin pourra simplement appeler cet endpoint avec
la cle admin existante — rien a casser cote commandes actuelles.

## Tests

Nouveau fichier `tests/test_audit_log.py` (22 tests, dont un cas de
revue : sentinelle courte `s3cr3t` expurgee du fichier et de
`/admin/events`) :

- (a) chaque evenement ecrit un record JSONL valide (UTC `Z`, acteur
  masque, motif, TTL) — unite + `POST /admin/maintenance` on/off,
  expiry TTL via `/admin/status`, `/admin/wake` (commandes `python -c`
  no-op, `healthy()` stubbe), `_power_on`/`_power_off_plug` succes/echec,
  `sleep_backend` complet ;
- (b) `GET /admin/events` : 401 sans cle / mauvaise cle, 200 avec cle
  haute et basse priorite, `limit` respecte/borne/400, sentinelle-secrete
  absente de la reponse **et** du fichier (y compris embeddee dans le
  `reason` et dans un `Bearer`), client basse priorite refuse sur les
  mutations sans aucun record ecrit ;
- (c) rotation par lignes et par octets (archives bornees, plus recents
  conserves), fichier absent/corrompu tolere, journal desactive ou
  chemin inutilisable fail-open, 200 enregistrements concurrents en
  lignes completes ;
- (d) chemin critique : chat servi normalement (mock upstream), reveil
  « deja pret » sans spam de journal ; suite existante verte (voir Proof
  du commit pour les compteurs exacts des deux lancements : `pytest -q`
  plain et avec `--basetemp`, le `tmp_path` par defaut de cette machine
  etant inaccessible en `PermissionError` WinError 5, preexistant).

## Limites

- Les eveils declenches par l'inference (proxy/realtime/model-cache) sont
  journalises sous `actor="system"` (pas de propagation du nom de client
  depuis `proxy.py` dans ce ticket) ; seuls `/admin/wake` et
  `/admin/sleep` attribuent un acteur humain.
- Pas d'evenement `sleep` separe : la coupure de prise de fin d'extinction
  est l'enregistrement `plug_off` (`reason="sleep"`) ; les extinctions
  annulees/refusees ne sont pas journalisees.
- A la lecture, tout le journal (courant + archives, ~3 Mo par defaut)
  est relu en memoire : acceptable pour un endpoint admin, a revisiter si
  `max_bytes` est releve massivement.
- `fsync` par enregistrement : negligeable a cette frequence (evenements
  admin/prise rares), aucun impact sur le chemin d'inference.
- Deploiement : **non fait** (hors carte). Au deploiement, verifier que le
  dossier d'etat (`/var/lib/bc250-gateway` en prod) est inscriptible par
  le processus gateway — sinon le journal reste muet en fail-open.