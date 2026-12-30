# Qwen 4 en français avec Basalt

[English below](#english)

Un petit script Python qui ajoute un ou plusieurs correctifs LoRA à une **copie** d'un modèle Qwen4-35B-A3B pour [Basalt](https://github.com/jesdga95/basalt).

> **Depuis Basalt 0.12.0, la fusion n'est plus obligatoire** : Basalt charge les LoRA directement. Voir [Sans fusion](#sans-fusion-avec-basalt-0120). Le script reste utile avec Basalt 0.11.0, ou pour avoir un seul fichier déjà corrigé.

Le but : moins de mots chinois et moins de mots inventés quand Qwen 4 écrit en français. Les mesures et les réglages sont expliqués dans [cet article](https://tazmenworld.com/2026/12/26/optimiser-qwen-4-francais/).

## Ce qu'il te faut

- le modèle Qwen4-35B-A3B au format `.basalt` en NVFP4 (testé avec Basalt 0.11.0 et 0.12.0)
- Python 3.9 ou plus récent, avec NumPy (`pip install numpy`)
- 34 Go de disque libre pour la copie
- les correctifs, à télécharger chez leurs auteurs :
  - [Multilingual Fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), de LPFchan
  - [langleak-fix](https://github.com/baguvics/qwen4-langleak-fix), de Baguvics

## Utilisation

```bash
python3 fusionner_lora.py Qwen4-35B-A3B-NVFP4.basalt \
  qwen4-35b-a3b-multilingual-fix.gguf,Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf \
  Qwen4-35B-A3B-NVFP4-multilingue-2.basalt
```

Compte environ une minute sur un SSD NVMe. Le fichier d'origine n'est jamais modifié.

Dans la configuration de Basalt, utilise ensuite la copie avec `"temperature": 0.3` pour la réponse et `"thinking-temperature": 1.0` pour la réflexion.

## Sans fusion, avec Basalt 0.12.0

Mets les LoRA dans une liste, dans `basalt_config.json`, puis redémarre Basalt :

```json
{
  "version": 2,
  "models": [{
    "model": "/models/Qwen4-35B-A3B-NVFP4.basalt",
    "alias": "qwen4-35b-basalt",
    "gpu": "0",
    "kv": "int8",
    "max-context": 262144,
    "temperature": 0.3,
    "adapter": [
      "/lora/qwen4-35b-a3b-multilingual-fix.gguf",
      "/lora/Qwen4-35B-A3B-langleak-fix-LoRA-v1.0-F16.gguf"
    ]
  }],
  "server": { "port": 8080, "thinking-temperature": 1.0 }
}
```

J'ai vérifié que les fichiers se chargent et que le modèle répond. Mes mesures de qualité du français, elles, ont été faites avec la copie fusionnée. D'après la documentation de Basalt, un petit LoRA chargé de cette façon coûte en général 5 à 15 % de vitesse.

## Moins de tokens pour coder dans OpenCode

[opencode-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted), de harness-hub, apprend à Qwen 4 à réfléchir moins longtemps dans [OpenCode](https://opencode.ai). Ajoute `"/lora/opencode-adapted/adapter_model.safetensors"` à la liste `adapter`, ou mets-le seul si ton modèle est déjà fusionné. Garde `adapter_config.json` dans le même dossier.

Mes mesures sur une RTX 5070 Ti 16 Go, avec la copie corrigée pour le français et Basalt 0.12.0, sur dix petits projets lancés quatre fois :

| | Sans | Avec |
|---|---|---|
| Projets réussis | 38 sur 40 | 37 sur 40 |
| Tokens par projet | 16 945 | **9 794** |
| Temps par projet | 128 s | **87 s** |

Garde la réponse à `"temperature": 0.3` : à 1.0, le français se dégrade. Le détail est dans [cet article](https://tazmenworld.com/2026/12/30/optimiser-qwen-4-opencode-lora/).

Ne fusionne pas ce LoRA avec le script : je ne l'ai pas testé ainsi.

## Bon à savoir

- langleak-fix fait des changements plus petits que le pas d'arrondi du modèle int8. Un arrondi classique en efface environ 90 %. Le script utilise un arrondi aléatoire (graine fixe), qui garde le correctif en moyenne.
- Le script vérifie l'empreinte SHA-256 des parties qu'il modifie et refuse un LoRA qui vise une partie non prise en charge.
- Le script a été testé avec les deux correctifs pour le français et ce modèle, rien d'autre.
- Il ne contient ni le modèle ni les correctifs. Leurs licences restent celles de leurs auteurs.

## English

A small Python script that merges one or more LoRA fixes into a **copy** of a Qwen4-35B-A3B model for [Basalt](https://github.com/jesdga95/basalt).

> **Since Basalt 0.12.0, merging is no longer required**: Basalt loads LoRAs directly. See "Without merging" below. The script is still useful with Basalt 0.11.0, or if you want a single, already fixed file.

The goal: fewer Chinese words and fewer made-up words when Qwen 4 writes in French. Measurements and settings are explained in [this article](https://tazmenworld.com/en/2026/12/26/optimize-qwen-4-for-french/).

**You need:** the Qwen4-35B-A3B model as an NVFP4 `.basalt` file (tested with Basalt 0.11.0 and 0.12.0), Python 3.9 or later with NumPy, 34 GB of free disk space, and the fixes from their authors: [Multilingual Fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) and [langleak-fix](https://github.com/baguvics/qwen4-langleak-fix).

**Usage:** the command is the same as above: source model, LoRA files separated by a comma, output file. The original file is never modified. Then point Basalt to the copy, with `"temperature": 0.3` and `"thinking-temperature": 1.0`.

**Without merging, with Basalt 0.12.0:** list the LoRA files under `adapter`, as in the [JSON example above](#sans-fusion-avec-basalt-0120), then restart Basalt. I checked that the files load and that the model answers. My French quality measurements were made with the merged copy. According to Basalt's documentation, a small LoRA loaded this way usually costs 5 to 15% of speed.

**Fewer tokens when coding in OpenCode:** [opencode-adapted](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted), by harness-hub, teaches Qwen 4 to think less in [OpenCode](https://opencode.ai). Add `"/lora/opencode-adapted/adapter_model.safetensors"` to the `adapter` list, or use it alone if your model is already merged. Keep `adapter_config.json` in the same folder. On an RTX 5070 Ti 16 GB, with the copy fixed for French and Basalt 0.12.0, ten small projects run four times each:

| | Without | With |
|---|---|---|
| Projects solved | 38 out of 40 | 37 out of 40 |
| Tokens per project | 16,945 | **9,794** |
| Time per project | 128 s | **87 s** |

Keep the answer at `"temperature": 0.3`: at 1.0, the French gets worse. Details are in [this article](https://tazmenworld.com/en/2026/12/30/optimize-qwen-4-opencode-lora/). Don't merge this LoRA with the script: I haven't tested it that way.

**Good to know:**

- langleak-fix makes changes smaller than the rounding step of the int8 model. Ordinary rounding erases about 90% of it. The script uses random rounding (fixed seed), which keeps the fix on average.
- It checks the SHA-256 of the parts it modifies, and refuses a LoRA that targets an unsupported part.
- The script was tested with the two French fixes and this model, nothing else. Its messages are in French.
- It includes neither the model nor the fixes. Their licenses remain those of their authors.

## Licence

Apache 2.0
