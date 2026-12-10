"""mirepro: CPU-only verification, statistics, tables and figures for the reproducibility package of

    Baltacı, Akgüneş and Demirbaş, "Compact Query Routing for Language Model Selection:
    Controlled Evaluation and Transfer on LLMRouterBench" (manuscript prepared for Applied Intelligence).

The package never trains a model and never contacts the network. It reads the recorded experiment outputs under
``thesis/`` (a file-level snapshot of the authors' private experiment repository, see ``provenance/``) and recomputes
the reported quantities from them.
"""

__version__ = "1.0.0"
