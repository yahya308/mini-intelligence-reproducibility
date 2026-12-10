"""GraphRouter (``baselines/GraphRouter/model``) through the benchmark's own code, with arrays instead of the CSV.

The official adaptor writes one CSV row per (query, model) with the 3,584 query-embedding numbers and the task
embedding as text, twice per row (about 34 GB for our data); ``prepare_data_for_GNN`` then parses every row into
Python lists. ``ArrayGraphRouter`` subclasses the router's ``graph_router_prediction`` and replaces only those two
steps: the data frame has the adaptor's columns except the two embedding strings, and the query/task embeddings
are given as arrays (one row per query, the values the JSON path would parse). Everything else is the original:
the seed, ``split_data`` (replication), ``form_data``, ``GNN_prediction`` (``EncoderDecoderNet``, two
``GeneralConv`` layers, AdamW, BCE, 32 masked passes per epoch) and ``train_validate`` with its test-set checkpoint
selection (``graph_nn.py`` 121-127, 156, 207). ``test_e08_graphrouter_equiv.py`` checks on a small subset that the
original CSV path and this wrapper give the same arrays, masks, metrics and weights.

Two evaluation helpers of ``GNN_prediction`` are overridden with vectorized versions that return the same values:
``compute_per_task_accuracy`` (whose ``for i in range(len(mask))`` loop over all edges runs twice per epoch and
would dominate 10,000 epochs) and ``compute_per_task_cost``. They also record each evaluation's per-query picks
(same forward pass as the original) so that the chosen checkpoint can be mapped back to records.

* Replication arm (prompt level): the adaptor's frame (one query per (dataset, prompt), "last record wins" scores
  and costs, min-max cost per task over all rows, train queries first within each task), ``split_data`` with
  ``split_ratio [0.7, 0.0, 0.3]`` (recovers the official split exactly; checked), the paper's 10,000 epochs, 20
  candidates, other settings from ``configs/config.yaml`` (seed 1881). Reported: the code's best test checkpoint
  and the last epoch.
* Fair arm (record level): explicit fit/validation/test masks; messages pass over fit edges only; the code's own
  selection criterion (mean score of the picked model) runs on the validation edges (``data_for_test`` :=
  validation data); cost normalized per task over fit rows only; the selected checkpoint routes the test rows
  once. Test query nodes stay in the graph without any visible edge (the method is transductive; their features
  also enter BatchNorm statistics), as in the original.
* Task vector: the dataset's description (``task``) or one constant text for every query (``constant``).
"""

import copy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import bench_bridge  # noqa: F401
from bench_bridge import install_graphrouter_utils_stub, install_wandb_stub, load_file_module, prompt_groups
from e08_common import BENCH, array_sha256

GR = BENCH / "baselines" / "GraphRouter"
PAPER_OVERRIDES = dict(train_epoch=10000, llm_num=20)  # Appendix B.3 "10,000 epochs"; 20 candidates


def paper_config(model_path, **overrides):
    config = yaml.safe_load((GR / "configs" / "config.yaml").read_text(encoding="utf-8"))
    config.update(PAPER_OVERRIDES)
    config.update(model_path=str(model_path), wandb_key="")
    config.update(overrides)
    return config


def load_graphrouter():
    install_graphrouter_utils_stub()
    model_dir = GR / "model"
    if str(model_dir) not in sys.path:
        sys.path.append(str(model_dir))
    graph_nn = load_file_module("graph_nn", model_dir / "graph_nn.py")
    mtgr = load_file_module("e08_graphrouter_mtgr", model_dir / "multi_task_graph_router.py")
    return mtgr, graph_nn


class PickLogger:
    """The ``wandb`` object handed to GNN_prediction: keeps per-epoch metrics and the picks of the best checkpoint
    (the code replaces ``best_test_metrics`` with a new dict exactly when it saves a new best, just before it calls
    ``wandb.log``) and of the last epoch."""

    def __init__(self):
        self._gnn, self._seen = None, None
        self.history = defaultdict(list)
        self.best_pick, self.best_epoch, self.last_pick = None, None, None
        self.epoch = 0

    @property
    def gnn(self):
        return self._gnn

    @gnn.setter
    def gnn(self, value):
        self._gnn, self._seen = value, value.best_test_metrics

    def log(self, payload, step=None):
        self.epoch += 1
        for key in ("test_result", "test_accuracy", "test_per_task_avg_acc", "train_loss", "test_loss"):
            if key in payload:
                self.history[key].append(float(payload[key]))
        gnn = self._gnn
        if gnn is not None:
            if gnn.best_test_metrics is not self._seen:
                self.best_pick, self.best_epoch = copy.deepcopy(gnn.last_pick), self.epoch
                self._seen = gnn.best_test_metrics
            self.last_pick = gnn.last_pick


def build_classes(mtgr, graph_nn):
    import torch

    class FastGNN(graph_nn.GNN_prediction):
        last_pick = None

        def _forward_masked(self, data):
            self.model.eval()
            mask = torch.tensor(data.edge_mask, dtype=torch.bool)
            edge_can_see = self.train_mask
            with torch.no_grad():
                edge_predict = self.model(task_id=data.task_id, query_features=data.query_features,
                                          llm_features=data.llm_features, edge_index=data.edge_index,
                                          edge_mask=mask, edge_can_see=edge_can_see, edge_weight=data.combined_edge)
            return mask, edge_predict

        def _query_indices(self, mask):
            llm_num = self.config["llm_num"]
            edges = torch.nonzero(mask.cpu()).flatten().numpy()
            return (edges[edges % llm_num == 0] // llm_num).tolist()

        def compute_per_task_accuracy(self, data, query_task_ids):
            mask, edge_predict = self._forward_masked(data)
            edge_predict = edge_predict.reshape(-1, self.config["llm_num"])
            predicted_llm_idx = torch.argmax(edge_predict, 1)
            combined_edge_masked = data.combined_edge[mask]
            score_matrix = combined_edge_masked[:, 2].reshape(-1, self.config["llm_num"])
            is_correct_matrix = (score_matrix > 0).to(dtype=torch.float32)
            is_correct = is_correct_matrix[torch.arange(len(predicted_llm_idx)), predicted_llm_idx].cpu().numpy()
            test_query_indices = self._query_indices(mask)
            self.last_pick = dict(query_index=np.asarray(test_query_indices, dtype=np.int64),
                                  pick=predicted_llm_idx.cpu().numpy().astype(np.int64))
            task_correct, task_total = defaultdict(int), defaultdict(int)
            for idx, query_idx in enumerate(test_query_indices):
                task_id = query_task_ids[query_idx]
                task_total[task_id] += 1
                if is_correct[idx] == 1:
                    task_correct[task_id] += 1
            return {task_id: task_correct[task_id] / task_total[task_id] for task_id in task_total}

        def compute_per_task_cost(self, data, query_task_ids):
            mask, edge_predict = self._forward_masked(data)
            edge_predict = edge_predict.reshape(-1, self.config["llm_num"])
            predicted_llm_idx = torch.argmax(edge_predict, 1).cpu().numpy()
            cost_source = "normalized"
            if hasattr(data, "cost_usd") and data.cost_usd is not None:
                cost_vec = data.cost_usd[mask]
                cost_source = "usd"
            else:
                cost_vec = data.combined_edge[mask][:, 1]
            cost_matrix = cost_vec.reshape(-1, self.config["llm_num"]).cpu().numpy()
            task_total_cost = defaultdict(float)
            for idx, query_idx in enumerate(self._query_indices(mask)):
                task_total_cost[query_task_ids[query_idx]] += cost_matrix[idx, predicted_llm_idx[idx]]
            return dict(task_total_cost), sum(task_total_cost.values()), cost_source

        def predict_picks(self, data):
            mask, edge_predict = self._forward_masked(data)
            picks = torch.argmax(edge_predict.reshape(-1, self.config["llm_num"]), 1).cpu().numpy()
            return np.asarray(self._query_indices(mask), dtype=np.int64), picks.astype(np.int64)

    class ArrayGraphRouter(mtgr.graph_router_prediction):
        """``graph_router_prediction`` built from a frame without embedding strings plus embedding arrays."""

        def __init__(self, data_df, query_emb, task_emb, llm_emb, llm_names, config, wandb, device, parts=None,
                     train=True):
            self.config = config
            self.wandb = wandb
            self.device = device
            self.data_df = data_df
            self.llm_names = list(llm_names)
            self.num_llms = len(self.llm_names)
            self.num_query = int(len(self.data_df) / self.num_llms)
            self.set_seed(self.config["seed"])
            self.llm_description_embedding = np.asarray(llm_emb, dtype=np.float32)
            self._query_emb, self._task_emb, self._parts = query_emb, task_emb, parts
            self.prepare_data_for_GNN()
            self.split_data()
            self.form_data = graph_nn.form_data(device)
            self.query_dim = self.query_embedding_list.shape[1]
            self.llm_dim = self.llm_description_embedding.shape[1]
            self.GNN_predict = FastGNN(query_feature_dim=self.query_dim, llm_feature_dim=self.llm_dim,
                                       hidden_features_size=self.config["embedding_dim"],
                                       in_edges_size=self.config["edge_dim"], wandb=self.wandb, config=self.config,
                                       device=device)
            if hasattr(self.wandb, "gnn"):
                self.wandb.gnn = self.GNN_predict
            if train:
                self.train_GNN()

        def prepare_data_for_GNN(self):
            unique_index_list = list(range(0, len(self.data_df), self.num_llms))
            query = np.asarray(self._query_emb, dtype=np.float32)
            task = np.asarray(self._task_emb, dtype=np.float32)
            if len(query) != self.num_query or len(task) != self.num_query:
                raise ValueError("One query and one task embedding per query are required")
            # The JSON path parses str(float(float32)) back into float64: the same numbers.
            self.query_embedding_list = query.astype(np.float64)
            self.task_embedding_list = task.astype(np.float64)
            self.effect_list = np.array(self.data_df["effect"].tolist())
            self.cost_list = np.array(self.data_df["cost"].tolist())
            if "cost_usd" in self.data_df.columns:
                self.cost_usd_list = np.array(self.data_df["cost_usd"].tolist())
            else:
                self.cost_usd_list = self.cost_list.copy()
            self.query_task_ids = self.data_df["task_id"].iloc[unique_index_list].tolist()

        def split_data(self):
            if self._parts is None:
                return super().split_data()
            # Explicit query partition (fair arm); the rest is split_data's own code after its split loop.
            row_ids = {name: [q * self.num_llms + j for q in np.asarray(qs) for j in range(self.num_llms)]
                       for name, qs in self._parts.items()}
            train_idx, validate_idx, test_idx = row_ids["fit"], row_ids["valid"], row_ids["test"]
            self.combined_edge = np.concatenate((self.cost_list.reshape(-1, 1), self.effect_list.reshape(-1, 1)), axis=1)
            self.scenario = self.config["scenario"]
            if self.scenario == "Performance First":
                self.effect_list = 1.0 * self.effect_list - 0.0 * self.cost_list
            elif self.scenario == "Balance":
                self.effect_list = 0.5 * self.effect_list - 0.5 * self.cost_list
            else:
                self.effect_list = 0.2 * self.effect_list - 0.8 * self.cost_list
            utility_matrix = self.effect_list.reshape(-1, self.num_llms)
            tie_atol = self.config.get("tie_atol", 1e-8)
            row_max = np.max(utility_matrix, axis=1, keepdims=True)
            tie_mask = np.isclose(utility_matrix, row_max, atol=tie_atol)
            self.label = tie_mask.astype(np.float32).reshape(-1, 1)
            self.edge_org_id = [num for num in range(self.num_query) for _ in range(self.num_llms)]
            self.edge_des_id = list(range(self.edge_org_id[0], self.edge_org_id[0] + self.num_llms)) * self.num_query
            self.mask_train = torch.zeros(len(self.edge_org_id))
            self.mask_train[train_idx] = 1
            self.mask_validate = torch.zeros(len(self.edge_org_id))
            self.mask_validate[validate_idx] = 1
            self.mask_test = torch.zeros(len(self.edge_org_id))
            self.mask_test[test_idx] = 1

        def _datasets(self):
            common = dict(task_id=self.task_embedding_list, query_feature=self.query_embedding_list,
                          llm_feature=self.llm_description_embedding, org_node=self.edge_org_id,
                          des_node=self.edge_des_id, edge_feature=self.effect_list, label=self.label,
                          combined_edge=self.combined_edge, train_mask=self.mask_train,
                          valide_mask=self.mask_validate, test_mask=self.mask_test, cost_usd=self.cost_usd_list)
            return {name: self.form_data.formulation(edge_mask=mask, **common)
                    for name, mask in (("train", self.mask_train), ("validate", self.mask_validate),
                                       ("test", self.mask_test))}

        def train_GNN(self):
            if self._parts is None:
                return super().train_GNN()
            data = self._datasets()
            self.data_for_GNN_train, self.data_for_GNN_validate, self.data_for_test = (
                data["train"], data["validate"], data["test"])
            # Fair arm: the code's checkpoint selection runs on the validation edges.
            self.GNN_predict.train_validate(data=self.data_for_GNN_train, data_validate=self.data_for_GNN_validate,
                                            data_for_test=self.data_for_GNN_validate,
                                            query_task_ids=self.query_task_ids)

    return FastGNN, ArrayGraphRouter


# ------------------------------------------------------------------------------------------------- frames

def normalize_costs(df, reference_mask=None):
    """The adaptor's per-task min-max normalization (``_normalize_costs_by_task``); with ``reference_mask`` the
    min and max come from those rows only (fair arm: fit rows)."""
    out = df["cost"].to_numpy(dtype=float).copy()
    for task in pd.unique(df["task_id"]):
        rows = (df["task_id"] == task).to_numpy()
        ref = rows if reference_mask is None else rows & reference_mask
        if not ref.any():
            out[rows] = 0.0
            continue
        costs = df["cost"].to_numpy(dtype=float)
        min_cost, max_cost = costs[ref].min(), costs[ref].max()
        out[rows] = (costs[rows] - min_cost) / (max_cost - min_cost) if max_cost > min_cost else 0.0
    df = df.copy()
    df["cost"] = out
    return df


def _rows_frame(queries, models, labels, costs):
    """queries: list of (task_id, prompt, record_index, source_row). One row per (query, model) in model order."""
    records = []
    for task_id, prompt, index, row in queries:
        for m, model in enumerate(models):
            records.append((task_id, prompt, index, model, float(labels[row, m]),
                            0.0 if costs is None else float(costs[row, m])))
    df = pd.DataFrame(records, columns=["task_id", "query", "record_index", "llm", "effect", "cost"])
    df["cost_usd"] = df["cost"]
    return df


def replication_frame(frame, models, train_rows, test_rows, costs):
    """The adaptor's router_data rows for one split (without the embedding columns). Returns (df, queries) where
    queries[q] = (task_id, prompt, record_index, last_row, is_test, rows)."""
    labels = frame[list(models)].to_numpy(dtype=float)
    queries = []
    for rows_set, is_test in ((train_rows, False), (test_rows, True)):
        for (dataset, prompt), rows in prompt_groups(frame, rows_set).items():
            index = int(frame.record_index.iat[rows[0]])
            queries.append((dataset, is_test, index, prompt, rows[-1], rows))
    queries.sort(key=lambda q: (q[0], q[1], q[2]))
    df = _rows_frame([(q[0], q[3], q[2], q[4]) for q in queries], models, labels, costs)
    df = normalize_costs(df)
    return df, [dict(task_id=q[0], prompt=q[3], record_index=q[2], last_row=q[4], is_test=q[1], rows=q[5])
                for q in queries]


def fair_frame(frame, models, part, costs):
    """Record-level router rows for one run: queries = the run's fit, validation and test records (frame order);
    cost normalized per task over fit rows only. Returns (df, query_rows, parts) with parts in query indices."""
    labels = frame[list(models)].to_numpy(dtype=float)
    universe = np.unique(np.concatenate([part["fit"], part["valid"], part["test"]]))
    position = {int(r): q for q, r in enumerate(universe)}
    queries = [(frame.dataset_id.iat[r], frame.prompt.iat[r], int(frame.record_index.iat[r]), int(r)) for r in universe]
    df = _rows_frame(queries, models, labels, costs)
    fit_rows = np.zeros(len(universe), dtype=bool)
    fit_rows[[position[int(r)] for r in part["fit"]]] = True
    df = normalize_costs(df, np.repeat(fit_rows, len(models)))
    parts = {name: np.asarray([position[int(r)] for r in part[key]], dtype=np.int64)
             for name, key in (("fit", "fit"), ("valid", "valid"), ("test", "test"))}
    return df, universe, parts


def query_task_matrices(table, prompts, datasets, task_mode):
    query = table.for_texts(list(prompts))
    if task_mode == "task":
        task = np.stack([table.description("task_description", d) for d in datasets])
    elif task_mode == "constant":
        task = np.repeat(table.description("constant_task", "constant_task")[None, :], len(prompts), axis=0)
    else:
        raise ValueError(task_mode)
    return query, task


def run_router(df, query, task, llm, models, config, device, parts=None):
    mtgr, graph_nn = load_graphrouter()
    _, ArrayGraphRouter = build_classes(mtgr, graph_nn)
    logger = PickLogger()
    install_wandb_stub()  # nothing else may reach the real wandb
    router = ArrayGraphRouter(df, query, task, llm, models, config, logger, device, parts=parts)
    return router, logger


def summarize(router, logger):
    gnn = router.GNN_predict
    hist = {k: np.asarray(v) for k, v in logger.history.items()}
    return dict(best=dict(epoch=logger.best_epoch, dataset_avg=gnn.best_test_metrics.get("dataset_avg_acc"),
                          sample_avg=gnn.best_test_metrics.get("sample_avg_acc"),
                          per_task=gnn.best_test_metrics.get("per_task_acc")),
                last=dict(epoch=logger.epoch, dataset_avg=gnn.last_epoch_metrics.get("dataset_avg_acc"),
                          sample_avg=gnn.last_epoch_metrics.get("sample_avg_acc"),
                          per_task=gnn.last_epoch_metrics.get("per_task_acc")),
                history_sha256=array_sha256(np.stack([hist.get("test_result", np.zeros(0)),
                                                      hist.get("test_accuracy", np.zeros(0))])) if hist else None,
                trainable_parameters=int(sum(p.numel() for p in gnn.model.parameters() if p.requires_grad))), hist


def picks_to_records(queries_rows, query_index, picks, positions, n):
    """Per-query picks -> per-record choices (every record of a merged prompt gets the prompt's pick)."""
    choices = np.full(n, -1, dtype=np.int64)
    for q, m in zip(query_index, picks):
        for row in queries_rows[int(q)]:
            if row in positions:
                choices[positions[row]] = int(m)
    return choices

