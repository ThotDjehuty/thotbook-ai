The learnt corpus (llm-knowledge)
=================================

``thotbook-know`` learns a research corpus — PDFs, LaTeX, Markdown, notebooks
— into a concept space that any model, local or not, can be questioned about.
The full description is ``crates/llm-knowledge/README.md``; this page gives
the definitions.

Concept space
-------------

Documents are cut into ~1 100-byte chunks and embedded with sublinear tf-idf
over unigrams and bigrams. A randomised SVD (Halko, two power iterations)
gives the rank-:math:`k` right singular basis :math:`V` (:math:`k = 128`).
The **reconstruction loss** of a unit chunk vector :math:`x` is

.. math::

   \ell(x) = 1 - \lVert x V \rVert^2 ,

the share of it the :math:`k` axes cannot express.

Summary
-------

A greedy column-subset selection over the document's sentence vectors keeps
the sentences that minimise the residual energy; the loss of the first
:math:`m` sentences is reported as a baseline.

Topology (optimiz-rs)
---------------------

* **Continents**: the :math:`H_0` persistence of the document cloud, followed
  along its merge tree; the cut is the scale with the most clusters of at
  least :math:`\max(5, n/100)` documents. Checked on every run: the
  :math:`H_0` deaths equal the minimum-spanning-tree edge lengths.
* **Communities**: Ng–Jordan–Weiss spectral clustering of ≤ 300 super-nodes.
* **Link weight** between documents :math:`i, j`:

  .. math::

     w_{ij} = \cos_{ij}\,\bigl(1 + \tfrac14 [\text{same continent}] + \tfrac14 [\text{same community}]\bigr)
              \bigl(\tfrac12 + \tfrac12 e^{-d_B(i,j)/\tau}\bigr)

  with :math:`d_B` the bottleneck distance between the documents' chunk-cloud
  :math:`H_0` diagrams and :math:`\tau` its median.

Egress and membership inference
-------------------------------

Every document is ``public`` (an arXiv paper, by file name or margin stamp),
``private`` (the default) or ``restricted``. Remote audiences — MCP clients,
hosted models — see public documents only: ranks instead of scores, results
over-fetched then filtered, a hidden document answers like a missing one, and
remote queries are rate-limited and logged. The shared training shards hold
public documents only.

Private spaces
--------------

``thotbook-know --space DIR`` learns one researcher's ``DIR/papers`` and
``DIR/knowledge`` alone (outputs ``DIR/_thotbook``, state ``DIR/.knowledge``):
the shared corpus never learns a space and a space never receives the shared
corpus.
