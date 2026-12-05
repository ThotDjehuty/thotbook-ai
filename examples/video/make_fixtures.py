#!/usr/bin/env python3
"""Build the demo transcripts used by `make video-demo`.

These are SYNTHETIC transcripts written for the demo — they are not captions of
any real video. They exist so the whole chain (analyse → course → zoom →
discover) runs on a machine with no network, no yt-dlp and no model, which is
also how the tests exercise it.
"""
from pathlib import Path

HERE = Path(__file__).parent


def vtt(blocks, per_block=8, cue_seconds=6.0):
    """Repeat each block into timed cues, one topic after another."""
    out = ["WEBVTT", ""]
    t = 0.0
    for block in blocks:
        for i in range(per_block):
            start, end = t, t + cue_seconds
            out.append(f"{fmt(start)} --> {fmt(end)}")
            out.append(block[i % len(block)])
            out.append("")
            t = end
    return "\n".join(out)


def fmt(s):
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    ms = int((s - int(s)) * 1000)
    return f"{h:02}:{m:02}:{sec:02}.{ms:03}"


RELATIVITY = [
    "La relativité générale décrit la gravitation comme la courbure de l'espace-temps, "
    "et les équations d'Einstein relient le tenseur de courbure au tenseur énergie-impulsion.",
    "La métrique de Schwarzschild donne le champ extérieur d'une masse sphérique, et "
    "son horizon marque la frontière causale du trou noir.",
    "Einstein (1915) publie les équations du champ, et Hilbert dérive la même année "
    "l'action qui porte aujourd'hui son nom.",
]

QUANTUM = [
    "La quantification canonique de la gravitation conduit à l'équation de Wheeler DeWitt, "
    "où la fonction d'onde de l'univers ne dépend d'aucun temps extérieur.",
    "La gravitation quantique à boucles décrit l'espace par des réseaux de spin, et l'aire "
    "comme un opérateur au spectre discret.",
    "Voir arXiv 1609.04747 pour une revue des approches de quantification non perturbative.",
]

STRINGS = [
    "La théorie des cordes remplace la particule ponctuelle par une corde étendue, dont les "
    "modes de vibration engendrent le spectre des champs, graviton compris.",
    "La correspondance AdS CFT de Maldacena (1997) relie une théorie de gravitation dans un "
    "espace anti de Sitter à une théorie conforme sur son bord.",
    "La dualité holographique suggère que l'information gravitationnelle se code sur une "
    "surface, et non dans le volume.",
]

MODIFIED = [
    "Les théories tenseur scalaire ajoutent un degré de liberté scalaire à la métrique, et "
    "Brans Dicke en est le prototype historique.",
    "La gravitation modifiée MOND change la loi de Newton aux très faibles accélérations "
    "plutôt que d'invoquer une matière sombre.",
    "Les contraintes observationnelles viennent des ondes gravitationnelles, dont la vitesse "
    "de propagation est mesurée égale à celle de la lumière.",
]

MARKETS = [
    "Le carnet d'ordres agrège la liquidité disponible, et le spread entre meilleure offre "
    "et meilleure demande mesure le coût immédiat d'exécution.",
    "L'impact de marché croît avec la racine carrée du volume échangé, ce que la littérature "
    "d'exécution optimale modélise depuis Almgren and Chriss, 2000.",
    "Un arbitrage statistique exploite la divergence temporaire entre deux instruments "
    "cointégrés, sous contrainte de risque et de coût de financement.",
]


def main():
    HERE.mkdir(parents=True, exist_ok=True)

    (HERE / "demo-beyond-einstein.vtt").write_text(
        vtt([RELATIVITY, QUANTUM, STRINGS, MODIFIED]), encoding="utf-8"
    )
    # A candidate that overlaps strongly on quantum gravity and strings.
    (HERE / "demo-candidate-quantum.vtt").write_text(
        vtt([QUANTUM, STRINGS]), encoding="utf-8"
    )
    # A candidate about something else entirely.
    (HERE / "demo-candidate-markets.vtt").write_text(
        vtt([MARKETS]), encoding="utf-8"
    )
    # A candidate that only touches the classical part.
    (HERE / "demo-candidate-relativity.vtt").write_text(
        vtt([RELATIVITY]), encoding="utf-8"
    )
    print("wrote 4 demo transcripts to", HERE)


if __name__ == "__main__":
    main()
