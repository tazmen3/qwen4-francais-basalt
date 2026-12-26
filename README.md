# Qwen 4 en français avec Basalt

[English below](#english)

Un petit script Python qui ajoute un ou plusieurs correctifs LoRA à une **copie** d'un modèle Qwen4-35B-A3B pour [Basalt](https://github.com/jesdga95/basalt). Basalt 0.11.0 ne sait pas charger de LoRA pour Qwen 4 : ici, le correctif est fusionné dans le fichier du modèle.

Le but : moins de mots chinois et moins de mots inventés quand Qwen 4 écrit en français. Les mesures et les réglages sont expliqués sur [tazmenworld.com](https://tazmenworld.com).

## Ce qu'il te faut

- le modèle Qwen4-35B-A3B au format `.basalt` en NVFP4 (testé avec Basalt 0.11.0)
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

## Bon à savoir

- langleak-fix fait des changements plus petits que le pas d'arrondi du modèle int8. Un arrondi classique en efface environ 90 %. Le script utilise un arrondi aléatoire (graine fixe), qui garde le correctif en moyenne.
- Le script vérifie l'empreinte SHA-256 des parties qu'il modifie et refuse un LoRA qui vise une partie non prise en charge.
- Il a été testé avec ces deux correctifs et ce modèle, rien d'autre.
- Il ne contient ni le modèle ni les correctifs. Leurs licences restent celles de leurs auteurs.

## English

A small Python script that merges one or more LoRA fixes into a **copy** of a Qwen4-35B-A3B model for [Basalt](https://github.com/jesdga95/basalt). Basalt 0.11.0 can't load a LoRA for Qwen 4, so the fix is merged into the model file.

The goal: fewer Chinese words and fewer made-up words when Qwen 4 writes in French. Measurements and settings are explained on [tazmenworld.com](https://tazmenworld.com/en/).

**You need:** the Qwen4-35B-A3B model as an NVFP4 `.basalt` file (tested with Basalt 0.11.0), Python 3.9 or later with NumPy, 34 GB of free disk space, and the fixes from their authors: [Multilingual Fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) and [langleak-fix](https://github.com/baguvics/qwen4-langleak-fix).

**Usage:** the command is the same as above: source model, LoRA files separated by a comma, output file. The original file is never modified. Then point Basalt to the copy, with `"temperature": 0.3` and `"thinking-temperature": 1.0`.

**Good to know:**

- langleak-fix makes changes smaller than the rounding step of the int8 model. Ordinary rounding erases about 90% of it. The script uses random rounding (fixed seed), which keeps the fix on average.
- It checks the SHA-256 of the parts it modifies, and refuses a LoRA that targets an unsupported part.
- It was tested with these two fixes and this model, nothing else. Its messages are in French.
- It includes neither the model nor the fixes. Their licenses remain those of their authors.

## Licence

Apache 2.0
