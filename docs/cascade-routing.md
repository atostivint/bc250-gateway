# Routage en cascade « Fast-Pack → Heavy » (ticket #360)

État : **expérimental, opt-in** (`cascade_enabled = false` par défaut). Implémenté
dans `cascade.py` et branché dans `proxy.py`, `config.py`, `admin.py`,
`metrics.py` et `models_cache.py`. Les tests unitaires/intégration vivent
dans `tests/test_cascade.py`.

## Principe

Le pack permanent de la carte (Nemotron-3.5-Bolt-E4B) répond en ~0,1–0,8 s
lorsqu'il est déjà chargé, tandis qu'un swap llama-swap vers Qwen3.6-35B-A3B
coûte 12–33 s. L'alias virtuel `bc250-auto-fast` exploite ce pack pour les
petites tâches, et n'escalade que lorsque la réponse rapide ne passe pas les
contrôles déterministes.

1. **Alias virtuel** `bc250-auto-fast` (configurable), accepté uniquement sur
   `POST /v1/chat/completions` et seulement si `[cascade] enabled = true`.
   Désactivé, il reste un modèle inconnu (404 `model_not_found`, comme avant).
   Activé, il apparaît en fin de `/v1/models` (`"virtual": true`) sans être
   écrit dans le cache disque.
2. **Décision avant admission** (`CascadeManager.plan`) :
   - streaming (`stream: true`), prompt estimé > `max_prompt_tokens` (8000),
     code complexe (bloc Markdown ≥ `complex_code_lines` lignes ou
     `max_tokens` > `complex_max_tokens`), ou pack rapide non chargé
     (`require_hot = true` et `sched.loaded_model != fast_model`) → l'alias est
     **réécrit vers le modèle lourd** avant la file d'admission, le wake, le
     slot-cache et le relais. Aucun swap spéculatif vers le pack rapide.
   - sinon (`cascade`) : premier appel au modèle rapide avec
     `logprobs: true`, **forcé** par la passerelle même si le client a envoyé
     `logprobs: false` ou `null` (sinon la porte `low_logprob` serait
     désactivée par le client). Les défauts `[reasoning_defaults]` indexés
     sur `fast_model` sont appliqués à cette copie ; ceux indexés sur
     `heavy_model` le sont à la copie lourde (escalade, réécriture directe ou
     fail-open).
3. **Validation déterministe** (`evaluate_response`) — escalade silencieuse si :
   - `finish_reason == "length"` (`truncated`) ou contenu vide (`empty`) ;
   - JSON invalide (`invalid_json`) ou non conforme au `response_format`
     `json_object` / `json_schema` (`schema_mismatch`) : avec un
     `response_format`, le contenu doit être du **JSON brut** (une clôture
     Markdown est refusée) ; le chemin `json_hint` seul (prompt demandant du
     JSON sans `response_format`, dernier message utilisateur) tolère un bloc
     clôturé unique. `NaN` / `Infinity` sont rejetés dans tous les cas.
     `enum` / `const` comparent les types JSON strictement (`true` ne satisfait
     pas `[1]`, `false` ne satisfait pas `const: 0`) et
     `additionalProperties: false` s'applique même sans `properties` ;
   - tool-call malformé (`malformed_tool_call`) : arguments non-JSON (ou
     `NaN`/`Infinity`) ou pas un objet, outil non déclaré, argument requis
     manquant, nom vide ; avec `tool_choice: "required"` ou un choix nommé
     `{"type": "function", "function": {"name": ...}}`, une réponse sans
     tool-call escalade en `missing_tool_call`, et un choix nommé exige que
     l'outil imposé soit effectivement appelé ;
   - **tous les choix** de `data["choices"]` sont validés (`n > 1` compris) : le
     premier choix invalide (refus, JSON, troncature, `low_logprob`, etc.)
     déclenche l'escalade ;
   - refus (`refusal`) ou incertitude (`uncertainty`) : listes de motifs FR/EN
     (`REFUSAL_PATTERNS`, `UNCERTAINTY_PATTERNS`) ;
   - `avg_logprob` sous `min_avg_logprob` (`low_logprob`) — moyenne des
     `choices[i].logprobs.content[].logprob` pour chaque choix, seulement si au
     moins `logprob_min_tokens` tokens portent une valeur.
4. **Escalade** : la requête **originale** (sans `logprobs` injecté, avec les
   `[reasoning_defaults]` du `heavy_model` appliqués sur la copie) est rejouée
   vers `heavy_model`. Toute panne du niveau 1 (HTTP non-2xx, timeout
   `fast_timeout_s`, erreur transport, corps illisible) escalade aussi. Si le
   modèle lourd échoue à son tour, le proxy rend le 502 habituel.

## Comportement fail-open

- Toute exception du routeur (planification, évaluation) retombe sur le chemin
  lourd normal (`x-bc250-cascade: direct:fail_open` ou
  `escalated:fail_open`), jamais sur une erreur 5xx ajoutée.
- `fast_is_hot` : le `loaded_model` du planificateur fait foi ; s'il est
  inconnu (process fraîchement démarré), `/running` de llama-swap est sondé
  (timeout `hot_probe_timeout_s`, cache `hot_check_ttl_s`). Une sonde en échec
  répond « pas chaud » (aucun swap spéculatif).
- Le slot-cache auto (#358) est **sauté** pour un plan cascade : le modèle servi
  n'est connu qu'après validation, un slot sauvegardé sous l'alias serait
  inutilisable. Les requêtes réécrites vers le lourd suivent le chemin normal
  (slot-cache actif).
- **Streaming** : `stream: true` avec l'alias est routé directement vers le
  modèle lourd (`x-bc250-cascade: direct:stream`) ; aucune cascade SSE n'est
  tentée (pas de buffering de flux).
- **`[reasoning_defaults]` par niveau** : comme le proxy applique ses défauts
  avant de connaître le niveau servi, `fast_payload` et `heavy_payload` (et la
  réécriture directe dans `proxy.py`) appliquent eux-mêmes les défauts du
  modèle réellement envoyé.

## Configuration

```toml
[cascade]
enabled = true
alias = "bc250-auto-fast"
fast_model = "NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL"
heavy_model = "Qwen3.6-35B-A3B-UD-IQ2_XXS"
max_prompt_tokens = 8000
complex_max_tokens = 2048
complex_code_lines = 12
fast_timeout_s = 30.0
heavy_timeout_s = 600.0
min_avg_logprob = -0.75
logprob_min_tokens = 3
json_hint = true
request_logprobs = true
require_hot = true
hot_probe_timeout_s = 1.5
hot_check_ttl_s = 5.0
```

Une configuration incohérente (modèles vides/identiques, alias égal à un vrai
id) est désactivée avec un avertissement. `min_avg_logprob` est borné à ≤ 0.

## Observabilité

- En-tête de réponse `x-bc250-cascade` : `fast`, `escalated:<raison>`,
  `direct:<raison>` (`stream`, `not_hot`, `long_prompt`, `complex`,
  `fail_open`).
- `/admin/status` → bloc `cascade` : configuration effective, compteurs
  (`alias_requests`, `cascade_attempts`, `fast_ok`, `escalated`,
  `direct_heavy`, `fail_open`, `fast_unavailable`), ventilation par raison,
  timings rapides (total, max, moyenne) et dernier événement `last`.
- `/metrics` : `bc250_gateway_cascade_enabled`,
  `bc250_gateway_cascade_requests_total{outcome="fast_ok|escalated|direct_heavy"}`,
  `bc250_gateway_cascade_escalations_total{reason="..."}`.

## Mesures réelles (BC-250, 2026-12-27)

Matériel/versions : BC-250 UMA 512 (14,84 Gio visibles, ~7,9 Gio disponibles au
repos), llama-swap v273, binaire prod `llama-patched-ca717f3-v3`, pack rapide
`NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL` déjà chargé (`--parallel 2`),
modèle lourd `Qwen3.6-35B-A3B-UD-IQ2_XXS`. La passerelle de production était
en maintenance (TTL) ; aucun changement k3s. Le forwarding TCP étant interdit
côté carte, le harnais local a piloté le vrai code `cascade.py` contre
llama-swap via un pont HTTP stdio SSH (les latences incluent la surcharge du
pont, non mesurée séparément ; les tokens/s viennent des `timings` serveur).

### Volet 1 — taux de résolution du 1er niveau

Corpus : **30 requêtes FR** (5 catégories × 6) : approbations Hindsight
(`approve`/`reason` en JSON), génération de titres, planifications cron en
JSON, extractions JSON, petites tâches code/FR. Réglages communs :
`temperature=0`, `seed=42`, `chat_template_kwargs.enable_thinking=false`,
`max_tokens=160`, seuil `min_avg_logprob=-0.75`. Notation par rubriques
déterministes (clés/types/valeurs JSON, mots-clés, longueur de titre, motifs de
code).

| Catégorie | Tâches | Acceptées niveau 1 | Rubrique OK |
|---|---:|---:|---:|
| Approbation Hindsight (JSON) | 6 | 6 | 6/6 |
| Titre court | 6 | 6 | 6/6 |
| Cron FR (JSON) | 6 | 6 | 6/6 |
| Extraction JSON | 6 | 6 | 6/6 |
| Petite tâche code/FR | 6 | 6 | 6/6 |
| **Total** | **30** | **30 (100 %)** | **30/30** |

- Aucune escalade déclenchée sur les 30 : `reasons = {}`.
- `avg_logprob` mesuré : moyenne −0,17, médiane −0,13, minimum −0,46,
  maximum 0,00 ; **0/30** sous −0,75. Le seuil par défaut −0,75 est donc
  calibré avec une marge (le minimum observé reste au-dessus).
- Latence niveau 1 : moyenne 545 ms, médiane 609 ms, p95 719 ms, min 281 ms,
  max 781 ms (30 requêtes séquentielles, pack chaud).

### Volet 1 — sous-ensemble alias ↔ Qwen3.6 (12 requêtes)

Sous-ensemble de 12 tâches (3 approbations, 2 titres, 2 crons, 2 extractions,
3 code/FR). Pour forcer le chemin cascade sur chaque requête du sous-ensemble,
le harnais a utilisé `require_hot = false` (en prod le défaut reste `true`) ;
toutes ont quand même été servies par le pack rapide déjà chargé.

| Mesure | Cascade alias (12) | Qwen3.6 direct (12) |
|---|---:|---:|
| Succès HTTP | 12/12 | 12/12 |
| Servi par le pack rapide | 12/12 (`x-bc250-cascade: fast`) | — |
| Escalades | 0 | — |
| Rubrique OK | **12/12** | **12/12** |
| Latence moyenne | 557 ms | 2 508 ms (dont 1er appel 23 625 ms) |
| Latence médiane | 609 ms | 602 ms |
| Latence p95 | 672 ms | 765 ms |

- **Parité qualité : 100 %** sur la rubrique (12/12 vs 12/12). Il s'agit d'une
  parité de conformité déterministe, pas d'une évaluation humaine.
- **Swaps évités** : 1 swap lourd mesuré (23,6 s) pour la rafale de 12 requêtes
  (la baseline Qwen paie le chargement au 1er appel). En production entrecoupée
  de trafic pack (Hindsight), chaque requête alias acceptée aurait sinon
  déclenché un swap lourd : **≈ 23,6 s économisées par requête acceptée
  (estimé)**. Retour pack après Qwen mesuré : 11,9 s.
- Températures du sous-ensemble : edge max 75 °C, Tctl max 79,6 °C ;
  MemAvailable min 2,91 Gio (Qwen chargé, ~10 Gio de GTT).

## Volet 2 — Hindsight en continuous batching (`--parallel 2/4/6`)

Binaire prod lancé directement (llama-swap arrêté pour la mesure) avec les
drapeaux de prod, seul `--parallel N` variant. Corpus : **12 chunks FR réels**
extraits de la banque Hindsight `coding-agent::BC250`
(`GET /documents/{id}/chunks`), 64 017 caractères au total (554 à 11 787
caractères par chunk), prompt d'extraction de faits en français,
`temperature=0`, `seed=42`, `enable_thinking=false`, 12 requêtes
concurrentes via un pool de N workers (chaque réponse lue en entier).

### A. Charge longue `-np 2` (12 chunks, `max_tokens=256`)

| Métrique | Valeur |
|---|---:|
| Chunks OK / total | 12/12 |
| Durée murale | 52,9 s |
| **Débit chunks/min** | **13,61** |
| Prompt tokens (total / agrégé) | 22 719 / 429,5 tok/s |
| Completion tokens (total / agrégé) | 3 021 / 57,1 tok/s |
| tok/s prédits par requête (moyenne) | 38,7 |
| Latence moyenne / médiane / p95 | 8,74 s / 9,33 s / 10,48 s |
| Température max edge / Tctl / CPU | **91,0 °C** ⚠ / **86,88 °C** ⚠ / 86 °C |
| MemAvailable min / GTT max | 8 127 Mio (7,94 Gio) / 5 546 Mio (5,42 Gio) |

⚠ **Seuils dépassés** (edge < 88 °C, Tctl < 86 °C) sur cette charge longue.
11/12 réponses coupées à `max_tokens=256` (`finish_reason=length`).

### B. Rafale courte comparable `-np 2 / 4 / 6` (4 chunks, `max_tokens=64`)

| Métrique | -np 2 | -np 4 | -np 6 |
|---|---:|---:|---:|
| Chunks OK / total | 4/4 | 4/4 | 4/4 |
| Durée murale | 7,04 s | 6,75 s | 6,53 s |
| **Chunks/min** | **34,07** | **35,54** | **36,77** |
| Prompt tokens agrégés/s | 851,8 | 888,6 | 919,5 |
| Completion tokens agrégés/s | 36,3 | 37,9 | 39,2 |
| tok/s prédits / requête (moyenne) | 39,8 | 22,1 | 16,9 |
| Latence médiane | 3,50 s | 6,73 s | 6,48 s |
| Latence p95 | 5,05 s | 6,74 s | 6,52 s |
| Edge max | **90,0 °C** ⚠ | **88,0 °C** ⚠ | 87,0 °C |
| Tctl max | 85,12 °C | 84,12 °C | 83,50 °C |
| MemAvailable min | 8 128 Mio | 8 154 Mio | 8 142 Mio |
| GTT max | 5 546 Mio | 5 532 Mio | 5 542 Mio |

### C. Complément `-np 2` (8 chunks, `max_tokens=96`)

27,86 chunks/min (17,23 s), prompt 674,4 tok/s, completion 44,6 tok/s,
latence médiane 4,45 s / p95 5,94 s, edge max **91,0 °C** ⚠, Tctl max
**86,12 °C** ⚠, MemAvailable min 8 124 Mio, GTT max 5 546 Mio.

### Lecture et recommandation

- **Le batching continu n'apporte que ~+8 % de débit agrégé** sur ce modèle,
  qui est saturé en calcul : de `-np 2` à `-np 6` (rafale B), chunks/min
  34,07 → 36,77 (+7,9 %), tokens prompt/s 851,8 → 919,5 (+7,9 %), tokens
  générés/s 36,3 → 39,2 (+8,0 %), tandis que la vitesse par flux s'effondre
  (39,8 → 16,9 tok/s, −58 %) et la latence par chunk double (3,5 s → 6,5 s).
- **Attention** : en rafale B, `-np 6` n'avait que 4 requêtes pour 6 slots
  (sous-utilisation) ; la mesure ne prouve donc pas la saturation à 6 flux
  réels. Elle montre déjà que le gain par rapport à `-np 4` est marginal
  (+3,5 %) et que le coût par requête chute.
- **Sweet spot recommandé : rester à `--parallel 2`** (config prod actuelle)
  ou, si le débit agrégé prime pour l'ingestion Hindsight et que la latence par
  chunk de ~6,7 s est acceptable, **`--parallel 4`** (+4,3 % seulement vs
  `-np 2`). **`-np 6` n'est pas justifié** par ces mesures : +3,5 % vs np4,
  latence/requête dégradée, et contexte par slot réduit à 10 922 tokens
  (`65536 / 6`) contre 16 384 à np4.
- **Enveloppe thermique** : le seuil edge 88 °C a été atteint ou dépassé dans
  toutes les charges d'extraction soutenues (max 90–91 °C), et Tctl a atteint
  86,9 °C en charge longue `-np 2`. Le refroidissement jusqu'à edge ≤ 63 °C /
  Tctl ≤ 72 °C entre les passes a pris plusieurs dizaines de secondes. Aucun
  OOM : MemAvailable est resté ≥ 8 124 Mio et GTT ≈ 5,5 Gio sur toutes les
  passes. Une exploitation durable à `-np 4/6` exigerait un refroidissement
  renforcé ou une limitation de durée des lots.

## Limites et ce qui n'a pas été mesuré

- **Mesuré** : 30 requêtes niveau 1 (1 passe chacune), sous-ensemble alias 12,
  Qwen3.6 direct 12, swaps 23,6 s / 11,9 s, rafale B np2/4/6 (4 chunks × 64),
  complément np2 (8 chunks × 96), charge longue np2 (12 chunks × 256).
- **Non mesuré / limites** :
  - Les branches d'escalade réelles (JSON invalide, tool-call malformé, refus,
    incertitude, `low_logprob`, timeout, 5xx) ne sont couvertes que par les
    37 tests unitaires/intégration : le modèle rapide a réussi 30/30, aucune
    escalade réelle n'a eu lieu. Le surcoût réel d'une escalade (swap lourd
    pendant la requête) n'a donc pas été chronométré de bout en bout.
  - Parité qualité = rubriques déterministes sur 12 tâches, une passe,
    `enable_thinking=false` ; pas de jugement humain ni de tâches longues/code
    complexe (celles-ci sont routées directement vers le lourd par conception).
  - Le sous-ensemble alias a tourné avec `require_hot = false` (override de
    mesure) ; le défaut prod `true` n'a pas été exercé sur carte pour
    l'escalade (seulement testé unitairement).
  - Volet 2 : `-np 4` et `-np 6` n'ont pas été mesurés sur la charge longue
    12 chunks × 256 ni avec ≥ 6 requêtes simultanées (limite thermique déjà
    atteinte à `-np 2`). `-np 6` sous-chargé en rafale B. Les 12 chunks
    proviennent d'une seule banque et incluent 3 chunks `gitlog` ; les sorties
    d'extraction ont été tronquées à 256 jetons (11/12), le débit mesure donc
    surtout préremplissage + génération plafonnée, pas la qualité d'extraction.
  - Les latences Volet 1 incluent la surcharge du pont SSH stdio (non
    chiffrée séparément) ; les latences Volet 2 sont locales à la carte.
