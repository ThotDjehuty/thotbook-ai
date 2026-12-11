# The paper

**AmentI: CPU-Only Training and Inference for Personal Language Models**
— M. Alvarez, preprint (62 pages).

- PDF: [https://hfthot-lab.eu/papers/thotbook-ai-arxiv.pdf](https://hfthot-lab.eu/papers/thotbook-ai-arxiv.pdf)
- Companion articles: [Paul Dirac, or the Art of Taking Square Roots](https://hfthot-lab.eu/blog/paul-dirac-square-roots.html)
  and [thotbook-ai: reading a video, finding a formula](https://hfthot-lab.eu/blog/thotbook-ai-llm-video-small-models.html)
- Sources: `papers/thotbook_ai_arxiv.tex`, the generated inputs
  `papers/gen_*.tex`, and the measurement scripts in `papers/code/`

The paper covers CPU-only training and serving, the privacy audit, federated
learning, physics-informed solvers and, since 0.6.0, video to knowledge (M8),
the learnt corpus (M9), the local-model router (M10), the retrieval benchmark
and the specialists-versus-single-model analysis.

## Rebuild

```sh
python papers/code/make_tex.py       # numbers -> papers/gen_*.tex
cd papers && pdflatex -interaction=nonstopmode thotbook_ai_arxiv.tex   # twice
./arxiv_bundle.sh                    # self-contained arXiv bundle + gates
```
