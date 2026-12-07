import torch
import gpytorch
from diffusiongym import D
from argparse import ArgumentParser

from .uncertainty_estimator import UncertaintyEstimator


class GPUncertaintyEstimator(UncertaintyEstimator[D]):
    # The uncertainty is the latent posterior variance; ABE takes its square root for sigma_t
    returns_variance = True

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        parser.add_argument("--gp_kernel", type=str, choices=["linear", "rbf", "tanimoto"], default="rbf",
                            help="'tanimoto' needs non-negative count features, e.g. --feat_source distance "
                                 "on a setup whose distance_features are fingerprints")
        parser.add_argument("--gp_lengthscale", type=float, default=0.1)
        parser.add_argument("--gp_noise", type=float, default=None,
                            help="Pins the likelihood noise variance; unset keeps gpytorch's default")
        parser.add_argument("--gp_ard", action="store_true", help="One RBF lengthscale per feature dimension")
        parser.add_argument("--gp_fit_steps", type=int, default=0,
                            help="Adam steps on the marginal likelihood per update, over the kernel; "
                                 "0 keeps --gp_lengthscale and the unit prior variance fixed")
        parser.add_argument("--gp_fit_lr", type=float, default=0.05)
        parser.add_argument("--gp_fit_noise", action="store_true",
                            help="Also learn the noise variance with the kernel; ignored when --gp_noise pins it")
        parser.add_argument("--gp_fit_outputscale", action="store_true",
                            help="Also learn the prior variance. Without it the prior stays at 1, which is the "
                                 "scale ABE's beta and lambda are tuned for, but is far above the 0.25 that "
                                 "+-0.5 labels actually carry, so sigma is not comparable across problems")

    def _init_estimator(self):
        feats = torch.empty(0, self.feat_dim, device=self.device)
        labels = torch.empty(0, device=self.device)

        self.likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
        if self.args.get("gp_noise") is not None:
            self.likelihood.noise = self.args["gp_noise"]
        self.model = GPModel(
            feats,
            labels,
            self.likelihood,
            kernel_type=self.args["gp_kernel"],
            lengthscale=self.args["gp_lengthscale"],
            ard_dims=self.feat_dim if self.args.get("gp_ard") else None,
        ).to(self.device)

        self.model.eval()
        self.likelihood.eval()

    def _update_estimator(self, feats: torch.Tensor, labels: torch.Tensor):
        self.model.set_train_data(feats, labels, strict=False)
        steps = self.args.get("gp_fit_steps", 0)
        if steps > 0 and len(labels) > 1:
            fit_noise = self.args.get("gp_fit_noise", False) and self.args.get("gp_noise") is None
            self.fit_hyperparameters(steps, self.args.get("gp_fit_lr", 0.05), fit_noise,
                                     self.args.get("gp_fit_outputscale", False))

    def state_dict(self) -> dict:
        # The training features are saved rather than recomputed: flow features are drawn with fresh noise
        # on every call, so recomputing them would resume on a different (if equivalent) surrogate
        return {
            "model": self.model.state_dict(),
            "likelihood": self.likelihood.state_dict(),
            "train_x": self.model.train_inputs[0].detach().cpu() if self.model.train_inputs is not None else None,
            "train_y": self.model.train_targets.detach().cpu() if self.model.train_targets is not None else None,
        }

    def load_state_dict(self, state: dict):
        if state["train_x"] is not None:
            self.model.set_train_data(state["train_x"].to(self.device), state["train_y"].to(self.device), strict=False)

        self.model.load_state_dict(state["model"])
        self.likelihood.load_state_dict(state["likelihood"])

    def fit_hyperparameters(self, steps: int, lr: float, fit_noise: bool = False, fit_outputscale: bool = False):
        """Maximises the marginal likelihood over the kernel, and optionally the noise, warm-started.

        The prior variance is held at 1 unless `fit_outputscale`, so by default sigma keeps the scale the
        half-bridge's beta and lambda are tuned for.

        :param steps: Adam steps.
        :param lr: Learning rate.
        :param fit_noise: Also learn the noise variance.
        :param fit_outputscale: Also learn the prior variance.
        """
        model, likelihood = self.model, self.likelihood
        model.train()
        likelihood.train()
        params = list(model.covar_module.base_kernel.parameters())
        if fit_outputscale:
            params.append(model.covar_module.raw_outputscale)
        if fit_noise:
            params += list(likelihood.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        x, y = model.train_inputs[0], model.train_targets
        with gpytorch.settings.max_cholesky_size(4096):
            for _ in range(steps):
                opt.zero_grad()
                loss = -mll(model(x), y)
                loss.backward()
                opt.step()
        model.eval()
        likelihood.eval()

    @property
    def lengthscale(self) -> list[float]:
        """:return: Current RBF lengthscales, empty for a kernel that has none."""
        ls = getattr(self.model.covar_module.base_kernel, "lengthscale", None)
        return [] if ls is None else ls.detach().flatten().tolist()

    @property
    def outputscale(self) -> float:
        """:return: Current prior variance."""
        return self.model.covar_module.outputscale.item()

    @property
    def noise(self) -> float:
        """:return: Current likelihood noise variance."""
        return self.likelihood.noise.item()

    def _mean_and_uncertainty(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with gpytorch.settings.fast_pred_var(), gpytorch.settings.max_root_decomposition_size(500):
            # Latent f, not the noisy predictive: same mean, and the variance differs only by the noise
            # constant, so DPS gradients are unchanged while ABE's sigma_t is purely epistemic
            posterior = self.model(feats)

        return posterior.mean, posterior.variance


class TanimotoKernel(gpytorch.kernels.Kernel):
    """Tanimoto similarity of count features: k(a, b) = |a and b| / |a or b|, PSD on non-negative vectors.

    This is one minus `MoleculeSetup.distance`, so a surrogate built on the same fingerprints reads the
    geometry ABE already groups, nets and certifies in, rather than a second, unrelated one. It has no
    hyperparameters, so there is no lengthscale for the marginal likelihood to run away with; only the
    enclosing ScaleKernel's prior variance is fitted.

    Two empty fingerprints score 0, matching that distance's convention that an unparseable molecule sits
    at distance 1 from everything, itself included.
    """

    is_stationary = False
    has_lengthscale = False

    def forward(self, x1, x2, diag=False, **params):
        if diag:
            inter = (x1 * x2).sum(-1)
            union = x1.sum(-1) + x2.sum(-1) - inter
        else:
            inter = x1 @ x2.transpose(-2, -1)
            union = x1.sum(-1).unsqueeze(-1) + x2.sum(-1).unsqueeze(-2) - inter
        return torch.where(union > 0, inter / union.clamp(min=1), torch.zeros_like(inter))


class GPModel(gpytorch.models.ExactGP):
    """Gaussian Process model with RBF kernel."""

    def __init__(self, train_x, train_y, likelihood, kernel_type: str = "rbf", lengthscale=0.1, ard_dims=None):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()

        if kernel_type == "rbf":
            # Bounded, so a learned lengthscale can neither collapse onto single points nor flatten the kernel
            kernel = gpytorch.kernels.RBFKernel(ard_num_dims=ard_dims,
                                                lengthscale_constraint=gpytorch.constraints.Interval(0.01, 10.0))
            kernel.lengthscale = lengthscale  # type: ignore
        elif kernel_type == "linear":
            kernel = gpytorch.kernels.LinearKernel()
        elif kernel_type == "tanimoto":
            kernel = TanimotoKernel()
        else:
            raise ValueError(f"Unsupported kernel type: {kernel_type}")

        # Scaled so the prior variance is a fitted quantity; pinned at 1 it reproduces the unscaled kernel
        self.covar_module = gpytorch.kernels.ScaleKernel(kernel)
        self.covar_module.outputscale = 1.0  # type: ignore

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)  # type: ignore
