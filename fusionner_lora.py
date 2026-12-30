#!/usr/bin/env python3
"""Fusionne un ou plusieurs LoRA (GGUF) dans une copie d'un modèle Qwen4 .basalt en NVFP4 (Basalt 0.11 et 0.12).

    python3 fusionner_lora.py SOURCE.basalt LORA.gguf[,LORA2.gguf] SORTIE.basalt [--echelle 1.0]

La source n'est jamais modifiée. Dans la copie, seules changent les parties visées par les LoRA (sections head_i8,
dense_i8 et dense), avec leur empreinte SHA-256. Un LoRA qui vise une autre partie est refusé.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

import numpy as np

HEADER = struct.Struct("<8sIIQBB6s32s")
ENTRY = struct.Struct("<64sQQ32sB15s")
TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def lire_lora(chemin):
    with open(chemin, "rb") as f:
        def r(t):
            return struct.unpack("<" + t, f.read(struct.calcsize("<" + t)))[0]

        def texte():
            return f.read(r("Q")).decode("utf-8")

        def valeur(t):
            if t == 8:
                return texte()
            if t == 9:
                e, n = r("I"), r("Q")
                return [valeur(e) for _ in range(n)]
            return r(TYPES[t])

        assert f.read(4) == b"GGUF", "pas un fichier GGUF"
        r("I")
        nt, nk = r("Q"), r("Q")
        meta = {}
        for _ in range(nk):
            k = texte()
            meta[k] = valeur(r("I"))
        infos = {}
        for _ in range(nt):
            nom = texte()
            dims = [r("Q") for _ in range(r("I"))]
            infos[nom] = (dims, r("I"), r("Q"))
        al = meta.get("general.alignment", 32)
        debut = (f.tell() + al - 1) // al * al
        tens = {}
        for nom, (dims, typ, off) in infos.items():
            dt = {0: np.float32, 1: np.float16}[typ]
            f.seek(debut + off)
            n = int(np.prod(dims))
            tens[nom] = np.frombuffer(f.read(n * dt().itemsize), dt).reshape(dims[::-1]).astype(np.float32)
    alpha = float(meta["adapter.lora.alpha"])
    paires = {}
    for nom in tens:
        assert nom.endswith((".lora_a", ".lora_b")), f"tenseur inattendu : {nom}"
        paires.setdefault(nom[:-7], {})[nom[-1]] = tens[nom]
    # même échelle que llama.cpp : alpha / rang de chaque tenseur
    return {n: (p["a"], p["b"], alpha / p["a"].shape[0]) for n, p in paires.items()}


def sections(f):
    f.seek(0)
    magic, version, n, taille, part, extra, _, _ = HEADER.unpack(f.read(HEADER.size))
    assert magic == b"BASALTMF" and version == 2 and extra == 0, "format .basalt non pris en charge"
    out = {}
    for i in range(n):
        pos = HEADER.size + i * ENTRY.size
        nom, off, nb, sha, _, _ = ENTRY.unpack(f.read(ENTRY.size))
        out[nom.rstrip(b"\0").decode()] = (pos, off, nb, sha)
    return out


# llama.cpp réunit deux matrices dans certains tenseurs ; Basalt les garde séparées (tools/convert/arch/qwen4exp.py)
MOITIES = {"attn_qkv_gate": ("attn_qkv", "attn_gate"), "ssm_beta_alpha": ("ssm_beta", "ssm_alpha")}


ALEA = np.random.default_rng(0)


def ajouter_int8(buf, off, soff, V, N, d, tirage):
    """Ajoute d à une matrice int8 (une échelle fp32 par ligne).

    tirage=False : arrondi au plus proche, pour un correctif bien plus grand que le pas int8.
    tirage=True : arrondi aléatoire. Un correctif plus petit que le pas serait effacé par l'arrondi au plus proche ;
    ici chaque code passe au suivant avec une probabilité égale à la fraction, donc le correctif est gardé en moyenne.
    """
    codes = np.frombuffer(buf, np.int8, V * N, off).reshape(V, N)
    ech = np.frombuffer(buf, np.float32, V, soff)
    rel, err, garde = [], [], np.zeros(2)
    for i in range(0, V, 8192):
        c, s, di = codes[i:i + 8192], ech[i:i + 8192], d(i, i + 8192)
        touche = np.abs(di).max(axis=1) > 0
        w = c.astype(np.float32) * s[:, None]
        w2 = w + di
        m = np.abs(w2).max(axis=1)
        e = np.where(m > 0, m / 127.0, s).astype(np.float32)
        if tirage:
            e = np.where(m <= 127.5 * s, s, e).astype(np.float32)      # garder l'échelle évite de tout arrondir à nouveau
        x = w2 / e[:, None]
        q = np.floor(x + ALEA.random(x.shape, np.float32)) if tirage else np.rint(x)
        q = np.clip(q, -127, 127).astype(np.int8)
        nw, neuf = np.linalg.norm(w, axis=1) + 1e-12, q * e[:, None]
        rel.append(np.linalg.norm(di, axis=1) / nw)
        err.append(np.where(touche, np.linalg.norm(neuf - w2, axis=1) / nw, 0))
        garde += (float(((neuf - w) * di).sum()), float((di * di).sum()))
        c[touche], s[touche] = q[touche], e[touche]
    return np.concatenate(rel), np.concatenate(err), garde


def ajouter_bf16(buf, off, V, N, d):
    """Ajoute d à une matrice BF16, avec le même arrondi aléatoire."""
    brut = np.frombuffer(buf, np.uint16, V * N, off).reshape(V, N)
    w = (brut.astype(np.uint32) << 16).view(np.float32)
    di = d(0, V)
    w2 = (w + di).astype(np.float32)
    brut[:] = ((w2.view(np.uint32).astype(np.uint64) + ALEA.integers(0, 1 << 16, w2.shape, np.uint64)) >> 16).astype(np.uint16)
    nw = np.linalg.norm(w, axis=1) + 1e-12
    neuf = (brut.astype(np.uint32) << 16).view(np.float32)
    return np.linalg.norm(di, axis=1) / nw, np.linalg.norm(neuf - w2, axis=1) / nw, np.array([float(((neuf - w) * di).sum()), float((di * di).sum())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("lora", help="un fichier, ou plusieurs séparés par une virgule")
    p.add_argument("sortie")
    p.add_argument("--echelle", type=float, default=1.0)
    a = p.parse_args()
    if os.path.exists(a.sortie):
        sys.exit(f"{a.sortie} existe déjà")

    with open(a.source, "rb") as f:
        sec = sections(f)

        def lire(nom):
            _, off, nb, sha = sec[nom]
            f.seek(off)
            b = bytearray(f.read(nb))
            assert hashlib.sha256(b).digest() == sha, f"la section {nom} de la source est abîmée"
            return b

        meta = json.loads(lire("meta"))
        index = {x[0]: x[1:] for x in (li.split() for li in lire("dense.index").decode().split("\n")) if len(x) > 8}
        bufs, stats = {}, {}
        for chemin in a.lora.split(","):
            for nom, (A, B, ech) in sorted(lire_lora(chemin).items()):
                ech *= a.echelle
                bloc, _, base = nom.removesuffix(".weight").rpartition(".")
                debut = 0
                for part in MOITIES.get(base, (base,)):
                    cible = (bloc + "." if bloc else "") + part + ".weight"
                    if cible == "output.weight":
                        s, t = "head_i8", {"offset": 0, "scales_offset": meta["head_i8"]["scales_offset"], "out": B.shape[0], "in": A.shape[1]}
                    elif cible in meta["dense_i8"]["tensors"]:
                        s, t = "dense_i8", meta["dense_i8"]["tensors"][cible]
                    elif cible in index and index[cible][1] == "4":          # 4 = BF16
                        x = index[cible]
                        s, t = "dense", {"offset": int(x[2]), "in": int(x[6]), "out": int(x[7])}
                        assert int(x[3]) == 2 * t["in"] * t["out"], f"{cible} : taille inattendue"
                    else:
                        sys.exit(f"{cible} : partie absente de ce modèle ou format non pris en charge")
                    V, N = t["out"], t["in"]
                    assert N == A.shape[1] and debut + V <= B.shape[0], f"{cible} : dimensions inattendues"
                    if s not in bufs:
                        bufs[s] = lire(s)
                    Bp = B[debut:debut + V]
                    d = lambda i, j, Bp=Bp: ech * (Bp[i:j] @ A)
                    r = ajouter_bf16(bufs[s], t["offset"], V, N, d) if s == "dense" else ajouter_int8(bufs[s], t["offset"], t["scales_offset"], V, N, d, s != "head_i8")
                    stats.setdefault((os.path.basename(chemin), part), []).append(r)
                    debut += V
                assert debut == B.shape[0], f"{nom} : {B.shape[0] - debut} lignes non placées"
    for (fic, part), L in stats.items():
        rel, err = (np.concatenate([x[k] for x in L]) for k in (0, 1))
        g = sum(x[2] for x in L)
        print(f"{fic[:34]:34} {part:12} {len(L):3} matrices | correctif / ligne : médiane {np.median(rel):.4f}, max {rel.max():.3f} | arrondi : médiane {np.median(err):.4f} | correctif gardé {100 * g[0] / g[1]:.0f} %")

    tmp = a.sortie + ".tmp"
    shutil.copyfile(a.source, tmp)
    with open(tmp, "r+b") as f:
        for nom, neuf in bufs.items():
            pos, off, nb, _ = sec[nom]
            assert len(neuf) == nb
            f.seek(off)
            f.write(neuf)
            f.seek(pos + 64 + 16)
            f.write(hashlib.sha256(neuf).digest())
        f.flush()
        os.fsync(f.fileno())
        for nom, neuf in bufs.items():
            assert sections(f)[nom][3] == hashlib.sha256(neuf).digest()
            f.seek(sec[nom][1])
            assert f.read(sec[nom][2]) == bytes(neuf), "relecture différente"
    os.rename(tmp, a.sortie)
    print("sections modifiées :", ", ".join(sorted(bufs)), "\nécrit :", a.sortie)


if __name__ == "__main__":
    main()
