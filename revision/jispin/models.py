"""Fit-only report learners and a shared task-specific RF fallback."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from .data import BUDGET_KEYS, Panel, full_receiver_history
from .reports import ByteRange, SourceReport, ThermalTransform


@dataclass(frozen=True)
class Method:
    id: str
    classes: int
    budget: str
    representation: str
    modality: str = "fused"
    receiver: str | None = None


METHODS = (
    Method("E-SI", 5, "8", "E-SI"),
    Method("E0-FUSE", 5, "8", "E0"),
    Method("E-SI-direct", 5, "8", "E-SI-direct"),
    Method("E-SI-noCSI", 5, "8", "E-SI", "thermal", "E-SI"),
    Method("E0-noCSI", 5, "8", "E0", "thermal", "E0-FUSE"),
    Method("PCA1", 5, "1", "PCA1"),
    Method("PCA8", 5, "8", "PCA8"),
    Method("DCT1", 5, "1", "DCT1"),
    Method("DCT8", 5, "8", "DCT8"),
    Method("FULL-FUSE", 5, "72", "FULL"),
    Method("TH-FULL", 5, "72", "FULL", "thermal", "FULL-FUSE"),
    Method("RF", 5, "8", "", "rf"),
    Method("RF-PROBE", 5, "0", "", "rf"),
    Method("PRIOR", 5, "0", "", "prior"),
    Method("B-S1", 2, "1", "S1"),
    Method("B-K8", 2, "8", "K8"),
    Method("B-FULL", 2, "72", "FULL-history"),
    Method("B-PCA1", 2, "1", "PCA1-history"),
    Method("B-PCA8", 2, "8", "PCA8-history"),
    Method("B-DCT1", 2, "1", "DCT1-history"),
    Method("B-DCT8", 2, "8", "DCT8-history"),
    Method("B-RF", 2, "1", "", "rf"),
    Method("B-TH-S1", 2, "1", "S1", "thermal", "B-S1"),
    Method("B-S1-noRetry", 2, "1-single", "S1", "fused", "B-S1"),
)
METHOD_BY_ID = {m.id: m for m in METHODS}


def mlp(width_in: int, hidden: int, width_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width_in, hidden), nn.GELU(), nn.Linear(hidden, width_out))


class Encoder(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = mlp(128, hidden, 8)

    def continuous(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value = self.continuous(x)
        quantized = torch.round(value * 255) / 255
        return value + (quantized - value).detach()

    @torch.no_grad()
    def pack(self, thermal: np.ndarray) -> np.ndarray:
        return torch.round(self.continuous(torch.from_numpy(thermal)) * 255).to(torch.uint8).numpy()


class Heads(nn.Module):
    """Same receiver architecture for each report of a given dimension."""
    def __init__(self, width_in: int, width_rf: int, hidden: int, classes: int) -> None:
        super().__init__()
        self.thermal = mlp(width_in, hidden, classes)
        self.joint = mlp(width_in + width_rf, hidden, classes)

    def both(self, q: torch.Tensor, rf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.thermal(q), self.joint(torch.cat((q, rf), dim=-1))


@dataclass
class Network:
    encoder: Encoder | None
    heads: Heads


@dataclass
class Fitted:
    transform: ThermalTransform
    classical: dict[tuple[str, int], SourceReport]
    compact_range: ByteRange
    thermal_s1: ExtraTreesClassifier
    rf_center: np.ndarray
    rf_scale: np.ndarray
    rf_networks: dict[int, nn.Module]
    networks: dict[str, list[Network]]
    priors: dict[int, np.ndarray]
    fit_rooms: tuple[str, ...]
    binary_oof: list[dict]
    train_log: list[dict]

    def normalize_csi(self, csi: np.ndarray) -> np.ndarray:
        return np.clip((csi - self.rf_center) / self.rf_scale, -8, 8).astype(np.float32)


def expand(thermal: np.ndarray, profiles: int) -> np.ndarray:
    return np.broadcast_to(thermal[:, :, None], thermal.shape[:2] + (profiles,) + thermal.shape[2:])


def flatten(data: np.ndarray) -> np.ndarray:
    return data.reshape(-1, data.shape[-1])


def to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.array(x, order="C", copy=True), dtype=torch.float32)


def train_minibatches(module: nn.Module, total: int, loss_fn, cfg: dict,
                      seed: int, epochs: int, label: str, log: list[dict],
                      *, separate_augmentation: bool = False) -> None:
    rng = torch.Generator(device="cpu").manual_seed(seed)
    augmentation = torch.Generator(device="cpu").manual_seed(seed + 500_000) if separate_augmentation else rng
    optimizer = torch.optim.AdamW(module.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    module.train()
    for epoch in range(epochs):
        losses = []
        for rows in torch.randperm(total, generator=rng).split(cfg["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(rows, augmentation, epoch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"nonfinite loss in {label}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        log.append({"training_id": label, "seed": seed, "epoch": epoch + 1,
                    "loss": float(np.mean(losses)), "batches": len(losses)})
    module.eval()


def fit_rf(features: np.ndarray, labels: np.ndarray, cfg: dict, classes: int,
           seed: int, log: list[dict]) -> nn.Module:
    torch.manual_seed(seed)
    network = mlp(features.shape[-1], cfg["hidden"], classes)
    csi, truth = to_tensor(features), torch.tensor(labels, dtype=torch.int64)
    train_minibatches(network, len(truth), lambda rows, _, epoch: F.cross_entropy(network(csi[rows]), truth[rows]),
                      cfg, seed, cfg["epochs_receiver"], f"RF-{classes}", log)
    return network


def fit_report_heads(q: np.ndarray, csi: np.ndarray, available: np.ndarray, labels: np.ndarray,
                     cfg: dict, classes: int, seed: int, label: str, log: list[dict],
                     *, encoder: Encoder | None = None, encoder_stage: bool = False,
                     with_side_info: bool = True, thermal_warmup: int = 0,
                     class_balanced: bool = False) -> Network:
    torch.manual_seed(seed)
    width = 8 if encoder_stage else q.shape[-1]
    heads = Heads(width, csi.shape[-1], cfg["hidden"], classes)
    module = nn.ModuleList([heads, encoder] if encoder_stage else [heads])
    q, rf = to_tensor(q), to_tensor(csi)
    y = torch.tensor(labels, dtype=torch.int64)
    observed = torch.tensor(available, dtype=torch.bool)
    weight = None
    if class_balanced:
        counts = torch.bincount(y, minlength=classes)
        if torch.any(counts == 0):
            raise ValueError("class-balanced training requires all classes")
        weight = len(y) / (classes * counts)

    def loss(rows: torch.Tensor, rng: torch.Generator, epoch: int) -> torch.Tensor:
        values = encoder(q[rows]) if encoder_stage else q[rows]
        thermal = heads.thermal(values)
        target = y[rows]
        if not with_side_info or epoch < thermal_warmup:
            return F.cross_entropy(thermal, target, weight=weight)
        use_rf = observed[rows] & (torch.rand(len(rows), generator=rng) >= cfg["outside_csi_training_drop"])
        jitter = torch.randn(rf[rows].shape, generator=rng) * cfg["csi_jitter_std"]
        joint = heads.joint(torch.cat((values, rf[rows] + jitter), dim=-1))
        combined = torch.where(use_rf[:, None], joint, thermal)
        return (F.cross_entropy(combined, target, weight=weight)
                + cfg["thermal_aux_weight"] * F.cross_entropy(thermal, target, weight=weight))

    epochs = cfg["epochs_encoder"] if encoder_stage else cfg["epochs_receiver"]
    train_minibatches(module, len(y), loss, cfg, seed, epochs, label, log,
                      separate_augmentation=encoder_stage)
    return Network(encoder, heads)


def fit_spatial_encoder(thermal: np.ndarray, csi: np.ndarray, available: np.ndarray,
                        labels: np.ndarray, config: dict, seed: int, name: str,
                        log: list[dict], *, with_side_info: bool, thermal_warmup: int = 0,
                        class_balanced: bool = False) -> tuple[Network, Network]:
    """Train one quantized encoder, then refit a receiver on its fixed bytes."""
    torch.manual_seed(seed)
    encoder = Encoder(config["hidden"])
    direct = fit_report_heads(thermal, csi, available, labels, config, 5, seed,
                              f"{name}-encoder", log, encoder=encoder, encoder_stage=True,
                              with_side_info=with_side_info, thermal_warmup=thermal_warmup,
                              class_balanced=class_balanced)
    encoder.requires_grad_(False)
    payload = encoder.pack(thermal)
    receiver = fit_report_heads(payload.astype(np.float32) / 255, csi, available,
                                labels, config, 5, seed + 100_000, f"{name}-receiver",
                                log, encoder=encoder, class_balanced=class_balanced)
    return direct, receiver


def pack_s1(model: ExtraTreesClassifier, dense: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(flatten(dense))[:, 1].reshape(dense.shape[:2])
    return np.rint(probabilities[..., None] * 255).astype(np.uint8)


def build_s1_scores(model: ExtraTreesClassifier, panel: Panel, folds: int) -> tuple[np.ndarray, list[dict]]:
    x = flatten(panel.dense)
    labels = (panel.y > 0).ravel()
    groups = np.repeat([session.room.id for session in panel.sessions], panel.y.shape[1])
    out_of_fold = np.full(len(labels), np.nan, dtype=np.float64)
    audit = []
    for index, (fit, validation) in enumerate(GroupKFold(n_splits=folds).split(x, labels, groups)):
        fit_rooms, held_rooms = set(groups[fit]), set(groups[validation])
        if fit_rooms & held_rooms or np.isfinite(out_of_fold[validation]).any():
            raise RuntimeError("binary stacking fit and validation overlap")
        fold_model = clone(model).set_params(random_state=model.random_state + index + 1)
        fold_model.fit(x[fit], labels[fit])
        out_of_fold[validation] = fold_model.predict_proba(x[validation])[:, 1]
        audit.append({"fold": index + 1, "fit_rooms": sorted(fit_rooms), "held_rooms": sorted(held_rooms),
                      "fit_windows": len(fit), "held_windows": len(validation)})
    if not np.isfinite(out_of_fold).all():
        raise RuntimeError("binary stacking lacks out-of-fold predictions")
    quantized = np.rint(255 * out_of_fold).astype(np.uint8).reshape(panel.y.shape + (1,))
    return quantized, audit


def prepare_reports(fitted: Fitted, panel: Panel, methods: tuple[Method, ...]) -> dict[str, np.ndarray]:
    needed = {method.representation for method in methods}
    encoded = {}
    if "FULL" in needed or "FULL-history" in needed:
        frame_bytes = fitted.transform.pack_full(panel.frames, panel.masks)
        frames, valid = fitted.transform.unpack_full(frame_bytes)
        if "FULL" in needed:
            encoded["FULL"] = fitted.transform.model_input(frames, valid)
        if "FULL-history" in needed:
            encoded["FULL-history"] = full_receiver_history(frames, valid, panel.links["72"].delivered)
    if "S1" in needed:
        encoded["S1"] = pack_s1(fitted.thermal_s1, panel.dense).astype(np.float32) / 255
    if "K8" in needed:
        encoded["K8"] = fitted.compact_range.pack(panel.compact).astype(np.float32) / 255
    for (kind, history), report in fitted.classical.items():
        names = {size: f"{kind}{size}" + ("-history" if history == 4 else "") for size in (1, 8)}
        if needed.intersection(names.values()):
            all_codes = report.pack(fitted.transform, panel.frames, panel.masks)
            for size, name in names.items():
                if name in needed:
                    encoded[name] = report.decode_prefix(all_codes[..., :size], size)
    if {"E-SI", "E0", "E-SI-direct"} & needed:
        encoded["neural_input"] = fitted.transform.model_input(panel.frames, panel.masks)
    return encoded


def fit_models(panel: Panel, cfg: dict) -> Fitted:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if any(s.room.role != "fit" for s in panel.sessions):
        raise ValueError("learner fit requires A/B fit rooms")
    start = perf_counter()
    transform = ThermalTransform.fit(panel.frames, panel.masks)
    room_ids = tuple(sorted({s.room.id for s in panel.sessions}))
    classical = {(kind, depth): SourceReport.fit(kind, depth, transform, panel.frames, panel.masks, room_ids)
                 for kind in ("PCA", "DCT") for depth in (1, 4)}
    y = panel.y
    s1 = ExtraTreesClassifier(n_estimators=480, min_samples_leaf=4, max_features="sqrt",
                              class_weight="balanced", random_state=725339, n_jobs=1)
    s1_training_bytes, s1_audit = build_s1_scores(s1, panel, cfg["binary_s1_group_folds"])
    s1.fit(flatten(panel.dense), (y > 0).ravel())
    feature_rows = panel.links["8"].csi[panel.links["8"].csi_available]
    center = feature_rows.mean(axis=0)
    scale = np.maximum(feature_rows.std(axis=0), .1)
    priors = {k: np.bincount((y > 0).ravel() if k == 2 else y.ravel(), minlength=k) / y.size
              for k in (2, 5)}
    fitted = Fitted(transform, classical, ByteRange.fit(flatten(panel.compact)), s1, center, scale,
                    {}, {}, priors, room_ids, s1_audit, [])
    for classes, budget in ((2, "1"), (5, "8")):
        link = panel.links[budget]
        rf_y = expand((y > 0) if classes == 2 else y, link.delivered.shape[-1])
        fitted.rf_networks[classes] = fit_rf(fitted.normalize_csi(link.csi[link.csi_available]),
                                             rf_y[link.csi_available], cfg, classes,
                                             cfg["model_seeds"][0], fitted.train_log)

    prepared = prepare_reports(fitted, panel, METHODS)
    prepared["S1"] = s1_training_bytes.astype(np.float32) / 255
    for method in METHODS:
        if method.receiver or method.modality != "fused" or method.id == "E-SI-direct":
            continue
        link = panel.links[method.budget]
        sent = link.delivered
        profile_count = sent.shape[-1]
        labels = expand((y > 0) if method.classes == 2 else y, profile_count)[sent]
        csi = fitted.normalize_csi(link.csi[sent])
        available = link.csi_available[sent]
        fitted.networks[method.id] = []
        if method.representation in {"E-SI", "E0"}:
            x = expand(prepared["neural_input"], profile_count)[sent]
            direct, receiver = fit_spatial_encoder(
                x, csi, available, labels, cfg, cfg["model_seeds"][0], method.id,
                fitted.train_log, with_side_info=method.representation == "E-SI")
            if method.id == "E-SI":
                fitted.networks["E-SI-direct"] = [direct]
            fitted.networks[method.id] = [receiver]
        else:
            x = prepared[method.representation]
            q = (x if x.ndim == 4 else expand(x, profile_count))[sent]
            fitted.networks[method.id].append(fit_report_heads(q, csi, available, labels,
                cfg, method.classes, cfg["model_seeds"][0] + 100_000, method.id, fitted.train_log))
    print(f"Fitted {len(fitted.networks)} receivers and two RF fallbacks in {perf_counter() - start:.1f} s",
          flush=True)
    return fitted


@dataclass(frozen=True)
class Scores:
    joint: np.ndarray | None
    thermal: np.ndarray | None
    rf: np.ndarray | None
    thermal_available: np.ndarray
    rf_available: np.ndarray
    prior: np.ndarray | None = None


@torch.no_grad()
def predict_scores(fitted: Fitted, panel: Panel, methods: tuple[Method, ...]) -> dict[str, Scores]:
    prepared = prepare_reports(fitted, panel, methods)
    results = {}
    rf_cache = {}
    heads_cache = {}
    for method in methods:
        link = panel.links[method.budget]
        if method.modality == "prior":
            no_evidence = np.zeros_like(link.delivered)
            results[method.id] = Scores(None, None, None, no_evidence, no_evidence,
                                        np.log(fitted.priors[method.classes]))
            continue
        thermal_available = link.delivered & (method.modality != "rf")
        rf_available = link.csi_available & (method.modality != "thermal")
        rf_key = (method.classes, method.budget)
        csi = to_tensor(fitted.normalize_csi(link.csi))
        if method.modality != "thermal" and rf_key not in rf_cache:
            rf_cache[rf_key] = fitted.rf_networks[method.classes](csi).numpy()
        rf_logits = rf_cache.get(rf_key) if method.modality != "thermal" else None
        thermal_logits, joint_logits = None, None
        if method.modality != "rf":
            receiver = method.receiver or method.id
            key = (receiver, method.budget)
            if key not in heads_cache:
                members = fitted.networks[receiver]
                if len(members) != 1:
                    raise ValueError(f"{receiver} must use one payload and receiver per reporting window")
                network = members[0]
                if network.encoder is None:
                    x = prepared[method.representation]
                else:
                    encoded = network.encoder.pack(prepared["neural_input"])
                    width, _ = BUDGET_KEYS[method.budget]
                    if encoded.dtype != np.uint8 or encoded.shape != panel.frames.shape[:2] + (width,):
                        raise RuntimeError(f"{method.id} emitted an incorrect payload")
                    x = encoded.astype(np.float32) / 255
                x = x if x.ndim == 4 else expand(x, link.delivered.shape[-1])
                logits, both = network.heads.both(to_tensor(x), csi)
                heads_cache[key] = logits.numpy(), both.numpy()
            thermal_logits, joint_logits = heads_cache[key]
        results[method.id] = Scores(joint_logits, thermal_logits, rf_logits,
                                    thermal_available, rf_available)
    return results
