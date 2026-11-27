"""One refinement of the native grid and supervised ownership of a track."""

import torch
from torch import nn
from torch.nn import functional as F

from src.model.direct_line_query import (
    LOCATABLE, assign, center_targets, continuous_centers, report_bce_by_view, report_labels,
    source_states,
)
from src.model.direct_line_report_context import sample_decoder
from src.model.direct_line_report_exactly_one import (
    exactly_one_by_view, sample_profile, source_owners, temporal_profile,
)


class RefinedLineQuery(nn.Module):
    def __init__(self, query, base_report, residual):
        super().__init__()
        self.query = query.requires_grad_(True)
        # The third-round report readout has been replaced by the locked base
        # plus the trainable residual. The base still passes input gradients.
        self.query.report = None
        self.base = base_report.requires_grad_(False)
        self.residual = residual
        self.refine = nn.Linear(residual.spectral.out_features, query.query.shape[-1], bias=False)
        nn.init.zeros_(self.refine.weight)

    def forward(self, decoded, bands):
        def profile(hz):
            return temporal_profile(sample_profile(bands, hz))

        def adjust(latent, hz):
            with torch.autocast(latent.device.type, enabled=False):
                values = self.residual.spectral(profile(hz).float())
            return latent + self.refine(values).to(latent.dtype)

        out = self.query(decoded, return_report_features=True, refine=adjust)
        hz = continuous_centers(out["center"], out["offset"])
        # Sampling differentiates through fractions of the selected frequency
        # cell only. Direct center supervision covers errors outside the gate.
        latent = out.pop("report_features")
        local = sample_decoder(decoded, hz)
        out["report"] = self.base(latent).squeeze(-1).float() + self.residual(
            latent, hz, local, profile(hz))
        return out


@torch.no_grad()
def staged_assignment(output, batch, position, reliable, fallback):
    pre = reliable & batch["before"][:, None]
    common = pre & batch["common_anchors"]
    pre = torch.where((common.sum(-1) >= 2)[..., None], common, pre)
    primary = pre.sum(-1) >= 2
    log_loc = output["state"].log_softmax(-1)[..., LOCATABLE]
    log_e = F.logsigmoid(output["instance"])[..., None]

    def cost(anchors):
        n = anchors.sum(-1).clamp_min(1)
        center = (position * anchors[:, None]).sum(-1) / n[:, None]
        state = (log_loc[:, :, None] * anchors[:, None]).sum(-1) / n[:, None]
        return center - log_e - state

    leading = assign(cost(pre), primary)
    j, q, _ = leading.T
    other = cost(fallback)
    other[j, q] = torch.inf
    remaining = assign(other, ~primary & (fallback.sum(-1) >= 2))
    return torch.cat((leading, remaining)).T, leading.T


def source_average(error, weight, scene, num_views):
    """First average frames within a source, then sources within a view."""
    n = weight.sum(-1)
    mean = (error * weight).sum(-1) / n.clamp_min(1)
    return average_sources(mean, n > 0, scene, num_views)


def average_sources(mean, valid, scene, num_views):
    sums = mean.new_zeros(num_views).scatter_add(0, scene, mean * valid)
    count = mean.new_zeros(num_views).scatter_add(0, scene, valid.to(mean.dtype))
    return sums / count.clamp_min(1), count > 0


def owner_supervision(z, hz, owners, position, leading, batch, reliable):
    j, q, s = leading
    applicable = batch["owner_sources"][j, s]
    j, q, s = j[applicable], q[applicable], s[applicable]
    trusted = reliable[j, s]
    weak = trusted & ~batch["before"][j] & ~batch["after"][j]
    post = trusted & batch["after"][j]
    rise = post & (post.cumsum(-1) <= 2) & (post.sum(-1, keepdim=True) >= 2)
    lane = owners[j] == s[:, None, None]
    allowed = owners[j, q] == s[:, None]
    misplaced = (hz[j, q].detach() - batch["f_hz"][j, s]).abs() > .75
    competition = allowed & (lane.sum(1) > 1)
    scores = z[j].masked_fill(~lane, -torch.finfo(z.dtype).max)
    contest = scores.logsumexp(1) - z[j, q]
    error = torch.where(misplaced, position[j, q, s],
                        torch.where(competition, contest, 0.))
    valid = (allowed | misplaced) & trusted
    phases = torch.stack((weak & valid, rise & valid))
    counts = phases.sum(-1)
    mean = (phases * error[None]).sum(-1) / counts.clamp_min(1)
    source = mean.sum(0) / (counts > 0).sum(0).clamp_min(1)
    active = phases.any(0)
    contributed = active.any(-1)
    n = len(z)
    view_loss = average_sources(source, contributed, j, n)
    frames = z.new_zeros(n, 3, dtype=torch.int64)
    frames.index_add_(0, j, torch.stack((contributed.long(), (active & misplaced).sum(-1),
                                         (active & competition).sum(-1)), dim=1))
    return view_loss, frames


@torch.no_grad()
def observable_reports(hz, batch, active, assigned):
    """Use the scored observation for reporting; keep trajectory supervision independent."""
    reportable = active & batch["position_valid"]
    if active.shape[1] >= 2:
        # In audited weak-off frames the paired intervention verified the surviving peak.
        reportable[:, 1] |= active[:, 1] & batch["audited_off"][:, 0]
    centers = hz.double()[:, :, None]
    near = (centers - batch["f_hz"].double()[:, None]).abs() <= .75
    eligible = near & reportable[:, None]
    count = eligible.sum(2)
    unique = count == 1
    lo, hi = batch["position_interval_hz"].double().unbind(-1)
    unresolved = active & ~reportable
    unknown_band = (unresolved[:, None] & (centers >= lo[:, None]) & (centers <= hi[:, None])).any(2)

    j, q, s = assigned
    positive = torch.zeros_like(hz, dtype=torch.bool)
    positive[j, q] = eligible[j, q, s] & unique[j, q]
    represented = torch.zeros_like(active)
    represented[j, s] = positive[j, q]
    duplicate = (eligible & represented[:, None]).any(2) & unique
    wrong = torch.zeros_like(positive)
    wrong[j, q] = reportable[j, s] & ~near[j, q, s] & unique[j, q]
    known_background = ~batch["native_background_unknown"][:, None, None] & (count == 0)
    audited_off = (near & batch["audited_off"][:, None]).any(2) & ~(near & active[:, None]).any(2)
    negative = (known_background | audited_off | duplicate | wrong) & ~unknown_band & ~positive
    # A scorable match has priority even where an unresolved interval overlaps it.
    # Preserve A's one-owner rule. Shared candidates do not teach a false identity.
    owners = eligible.long().argmax(2).masked_fill(~unique | wrong, -1)
    return positive, negative, owners


def losses_by_view(output, batch, with_owner, *, score_aligned=False):
    _, position, loc, trusted, anchors, active = center_targets(output, batch, source_report=True)
    assigned, leading = staged_assignment(output, batch, position.detach(), trusted, anchors)
    j, q, s = assigned
    n = len(output["report"])
    instance = torch.zeros_like(output["instance"], dtype=torch.bool)
    instance[j, q] = True
    complete = (instance.sum(1) == batch["present"].sum(1)) & ~batch["native_background_unknown"]
    empty = complete[:, None] & ~instance
    error = F.binary_cross_entropy_with_logits(output["instance"], instance.float(), reduction="none")
    existence = sum((error * m).sum(1) / m.sum(1).clamp_min(1) for m in (instance, empty))

    states = source_states(batch, active, trusted, loc, source_report=True, expanded=True)[j, s]
    error = F.cross_entropy(output["state"][j, q].transpose(1, 2), states, ignore_index=-100, reduction="none")
    state = source_average(error, states != -100, j, n)
    center = source_average(position[j, q, s], trusted[j, s], j, n)

    hz = continuous_centers(output["center"], output["offset"])
    if score_aligned:
        if with_owner:
            raise ValueError("The observability comparison uses the round-seven A loss.")
        pos, negative, owners = observable_reports(hz, batch, active, assigned)
    else:
        pos, reasons = report_labels(output, batch, trusted, active, assigned)
        owners, _ = source_owners(hz.detach(), batch, trusted, active, reasons[2])
        negative = torch.stack(reasons).any(0)
    report = sum(report_bce_by_view(output["report"], pos, negative))
    groups = exactly_one_by_view(output["report"], owners, pos)
    basic = ((existence, None), state, center, (report, None), groups)
    if not with_owner:
        return basic, None, None
    owner, frames = owner_supervision(output["report"], hz, owners, position, leading, batch, trusted)
    return basic, owner, frames
