from typing import Generic, Any, Callable, Optional
from abc import ABC, abstractmethod

import torch
from diffusiongym import D, BaseModel, Environment, DDTensor
from matplotlib.figure import Figure
from pathlib import Path
from argparse import ArgumentParser

from adm.ctmc import CategoricalState, ClockMap
from adm.uncertainty import UncertaintyEstimator
from adm.utils import Batch


class ProblemSetup(ABC, Generic[D]):
    def __init__(self, args: dict[str, Any]):
        """Initialize the problem setup with given arguments.

        Parameters
        ----------
        args : dict[str, Any]
            A dictionary of arguments to configure the problem setup.
        """
        pass

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        """Add problem setup specific arguments to the parser.

        Parameters
        ----------
        parser : ArgumentParser
            The argument parser to which to add arguments.
        """
        pass

    @property
    @abstractmethod
    def base_model(self) -> BaseModel[D]:
        """The (data pre-trained) generative flow model used in the problem setup."""
        raise NotImplementedError

    @abstractmethod
    def validity(self, samples: D, kwargs: dict[str, Any]) -> torch.Tensor:
        """Validity/verifier function that checks whether a sample is valid or not.

        Parameters
        ----------
        samples : D
            The samples to check.
        kwargs : dict
            The keyword arguments used to generate the samples.

        Returns
        -------
        torch.Tensor
            A boolean tensor indicating whether each sample is valid.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def feature_layer(self) -> str:
        """The name of the layer from which to extract features for the GP."""
        raise NotImplementedError

    def is_solved(self, batch: Batch[D]) -> bool:
        """Whether an exploration batch has solved the problem, e.g., reached a target region. Only
        used to stop exploration early when `stop_when_solved` is set.

        Parameters
        ----------
        batch : Batch[D]
            The sample.
        Returns
        -------
        bool
            Whether the problem is solved.
        """
        return False

    def disperse(
        self,
        env: Environment[D],
        latents: D,
        scale: float,
        noise: Callable[[int, int], torch.Tensor],
    ) -> D:
        """Perturbs latents under ABE's reference process; non-tensor latents must override this.

        :param env: Environment of the current model.
        :param latents: Latents to perturb.
        :param scale: Scale of the perturbation.
        :param noise: Samples n displacements of dimension d under the reference law.
        :return: Perturbed latents.
        """
        if not isinstance(latents, DDTensor):
            raise NotImplementedError(f"{type(self).__name__} must implement `disperse` for {type(latents).__name__} latents")

        disp = noise(len(latents), latents.data[0].numel()).to(latents.data.device)
        return DDTensor(latents.data + disp.reshape(latents.data.shape))  # type: ignore

    def categorical_fields(self) -> tuple[list[int], list[float]]:
        """Describes the categorical fields the CTMC reference acts on.

        :return: Number of classes and jump rate of each field.
        """
        raise NotImplementedError(f"{type(self).__name__} has no categorical fields for the CTMC reference")

    def encode_categorical(self, latents: D) -> CategoricalState:
        """Encodes latents as a categorical state, in the field order of categorical_fields.

        :param latents: Latents.
        :return: The categorical state.
        """
        raise NotImplementedError(f"{type(self).__name__} has no categorical fields for the CTMC reference")

    def decode_categorical(self, latents: D, tokens: torch.Tensor) -> D:
        """Sets the categorical coordinates of latents, keeping everything else.

        :param latents: Latents.
        :param tokens: New classes on the layout of encode_categorical(latents).
        :return: Updated latents.
        """
        raise NotImplementedError(f"{type(self).__name__} has no categorical fields for the CTMC reference")

    def heat_clock_map(self, state: CategoricalState, heat_time: float) -> ClockMap:
        """Builds the clock map that smooths the CTMC clock over the latents' topology.

        :param state: Categorical state.
        :param heat_time: Heat time of the kernels.
        :return: The clock map.
        """
        raise NotImplementedError(f"{type(self).__name__} has no topology for a heat clock")

    def distance_features(self, latents: D) -> Optional[torch.Tensor]:
        """Computes the features ABE measures distances in; flattened tensors by default.

        :param latents: Latents.
        :return: Features of shape (n, d), or None to use the uncertainty estimator's.
        """
        if isinstance(latents, DDTensor):
            return latents.data.flatten(1)

        return None

    def distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Computes pairwise distances between features; Euclidean by default.

        :param a: Features of shape (n, d).
        :param b: Features of shape (m, d).
        :return: Distances of shape (n, m).
        """
        return torch.cdist(a, b)

    def postprocess_latents(self, batch: Batch[D]) -> D:
        """Post-process latents generated from the base model.

        Parameters
        ----------
        batch : Batch[D]
            The sample.

        Returns
        -------
        latent : D
            The post-processed latents.
        """
        return batch.latents

    @abstractmethod
    def postprocess_features(self, latents: D, feats: Any) -> torch.Tensor:
        """Post-process features extracted from the base model.

        Parameters
        ----------
        latents : D
            The batch.
        feats : Any
            The raw features extracted from the base model.

        Returns
        -------
        features : torch.Tensor
            The post-processed features.
        """
        raise NotImplementedError

    @abstractmethod
    def visualize_sample(self, env: Environment[D], uncertainty: UncertaintyEstimator[D], batch: Batch[D]) -> Figure:
        """Produce a matplotlib figure for visualizing the sample in the problem setup.

        Parameters
        ----------
        env : Environment[D]
            The environment in which the samples were generated.
        uncertainty : UncertaintyEstimator[D]
            Current uncertainty estimator.
        batch : Batch[D]
            The batch.
        """
        raise NotImplementedError

    @abstractmethod
    def save_samples(self, samples: D, kwargs: dict, dir: Path) -> bool:
        """Save a batch of samples to the disk.

        Parameters
        ----------
        samples : D
            The samples to save.
        kwargs : dict
            The keyword arguments used to generate the samples.
        dir : Path
            The directory where to save the samples, without extension.

        Returns
        -------            
        bool
            Whether the samples were saved successfully or not.

        Notes
        -----
        You do not need to save all keyword arguments, only the ones that might be necessary for
        evalation. For example, for Stable Diffusion, the encoder_hidden_states are not important,
        but the prompts are.
        """
        raise NotImplementedError

    @abstractmethod
    def load_samples(self, dir: Path) -> tuple[D, dict]:
        """Load a batch of samples from the disk, saved by `save_samples`.

        Parameters
        ----------
        dir : Path
            The directory from which to load the samples.

        Returns
        -------
        tuple[D, dict] 
            A tuple of the loaded samples and their corresponding keyword arguments.
        """
        raise NotImplementedError

    def eval_sampling_kwargs(self, n: int) -> dict[str, Any]:
        """Provide keyword arguments for sampling during evaluation.

        Parameters
        ----------
        n : int
            The number of samples to be drawn.

        Returns
        -------
        dict[str, Any]
            A dictionary of keyword arguments for sampling.
        """
        return {}

    def compute_metrics(self, samples: D, kwargs: dict) -> dict[str, float]:
        """Compute global metrics for the problem setup.
        
        Parameters
        ----------
        samples : D
            The samples to compute metrics on.
        kwargs : dict
            The keyword arguments used to generate the samples.

        Returns
        -------
        dict[str, float]
            A dictionary of computed metrics.
        """
        return dict()

    def compute_sample_metrics(self, samples: D, kwargs: dict) -> list[dict[str, float]]:
        """Compute relevant metrics on individual samples.

        Parameters
        ----------
        samples : D
            The samples to compute metrics on.
        kwargs : dict
            The keyword arguments used to generate the samples.

        Returns
        -------
        list[dict[str, float]]
            A list of dictionaries of computed metrics for each sample.
        """
        return [{} for _ in range(len(samples))]
