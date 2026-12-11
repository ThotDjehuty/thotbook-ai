# Video to knowledge (`llm-video`)

`llm-video` turns the captions of a YouTube video into topics, chapters,
quotable passages, a course or a paper, a zoom into the research corpus and a
list of neighbouring videos. **Geometry decides the structure; a language
model, when one is available, only names it.** No language model is needed on
the measured path.

```{mermaid}
flowchart LR
    Y[YouTube URL] --> F[Captions<br/>original audio track]
    F --> N[Proper nouns<br/>repaired from metadata]
    N --> W[30 s windows<br/>nomic-embed 137M]
    W --> S[Topic simplex<br/>Fisher-Rao speed]
    S --> T[Topics, chapters,<br/>quotes by attention]
    T --> C[Course / paper]
    T --> Z[Zoom into the corpus<br/>MCP to llm-knowledge]
    T --> D[Neighbouring videos<br/>Frechet means]
```

## Captions: which track, in which order

Only captions and metadata are read (title, channel, audio language, tags,
chapters); no audio or video is downloaded. `yt-dlp` is asked, in order, for:

1. human subtitles in the wanted languages (never translated);
2. the speech-recognition track of the video's **own audio language**, read
   from the first call's metadata;
3. the speech-recognition tracks of the wanted languages;
4. only last, a machine-translated track.

The order is not cosmetic. YouTube answers `429 Too Many Requests` to
translated tracks far more readily than to original ones, and an AI-dubbed
video carries one "original" recognition track per dub: asking for "any
original track" returned an Arabic transcript of an English lecture. A
JavaScript runtime (`node`) is passed to `yt-dlp` when `deno` is missing.

## Proper nouns

Speech recognition spells names it does not know by ear (*Drack*, *Durac*,
*Fineman*). The title, tags and chapter titles form a lexicon, and a caption
word is replaced only if

1. it is capitalised away from the start of a sentence,
2. it never occurs in lower case in the transcript,
3. it shares a Soundex-style consonant key with exactly one lexicon name, and
4. its edit distance to that name is at most half the name's length.

A wrong correction costs more than a misspelling left in place, so the rule is
one-sided by design. Every applied rule is written to `analysis.json`
(`name_repairs`).

## Geometry

Each window is a point $p_t$ of the topic simplex (plus a background
coordinate for speech that resembles no topic). Distances are Fisher-Rao
geodesics and the **semantic speed** is the information the speaker changes per
second:

$$
d_{FR}(p,q) = 2\arccos\sum_k\sqrt{p_k q_k}, \qquad
v_t = \frac{d_{FR}(p_t, p_{t+1})}{\Delta t} .
$$

## Measured on a real video

The Dirac tribute video (5 min 43 s, ten physicists' remarks read aloud),
analysed for the article [*Paul Dirac, or the Art of Taking Square Roots*](https://hfthot-lab.eu/blog/paul-dirac-square-roots.html):

| Quantity | Value |
|---|---|
| Windows / topics | 17 / 3 |
| Topic shares | 31.8 % · 20.1 % · 18.9 % |
| Background share | 29.1 % |
| Misheard names (recoverable) | 45 (40) |
| Repairs / rules | 25 / 10 |
| Repair precision | 1.00 |
| Repair recall, all / recoverable | 0.56 / 0.625 |
| Speed peaks on a real chapter break | 3 of 3 |
| Language-model calls | 0 |
| Wall time, fetch + analysis | 17.4 s |
| Wall time, analysis only | 3.4–4.0 s |
| Resident memory, analysis / embedder | 9 MB / 389 MB |

## Command line

```sh
make video-analyse VIDEO=https://www.youtube.com/watch?v=swgDMpRgvkI
make video-course  VIDEO=swgDMpRgvkI           # PAPER=1 for the LaTeX synthesis
make video-zoom    VIDEO=swgDMpRgvkI TOPIC_ID=1 QUESTION="square root of a matrix"
make video-discover VIDEO=swgDMpRgvkI
make video-demo                                # the whole chain offline
```

Everything degrades rather than fails: no `yt-dlp` falls back to HTTP
captions, no embedding server to a hashed lexical embedder, no language model
to TF-IDF labels — and the output says which path produced it.
