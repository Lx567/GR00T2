"""Cosmos-Predict2.5 Rectified Flow Schedule & Pure-PyTorch FlowUniPCMultistepScheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Exact Cosmos-Predict2.5 Rectified Flow Schedule (Noise-Minus-Data Convention)
# ---------------------------------------------------------------------------


class RectifiedFlowSchedule:
    """Exact Cosmos-Predict2.5 Rectified Flow + GR00T 2 Eq. (10) noise-minus-data schedule.

    Conventions (100% identical to `cosmos_predict2/_src/predict2/schedulers/rectified_flow.py`
    and GR00T 2 whitepaper Eq. 10):
      - Clean data at `sigma = 0.0`, pure Gaussian noise at `sigma = 1.0`.
      - Interpolation: `x_t = (1 - sigma) * x0 + sigma * eps`
      - Velocity target: `v_target = eps - x0` (noise minus data!)
      - Clean reconstruction: `x0_hat = x_t - sigma * v_pred`
      - Noise reconstruction: `eps_hat = x_t + (1 - sigma) * v_pred`
      - Shifted logit-normal sampling (`shift = 5.0` default):
            `u = sigmoid(z), z ~ N(0, 1)`
            `sigma = shift * u / (1 + (shift - 1) * u)`
    """

    def __init__(
        self,
        train_time_distribution: str = "logitnormal",
        shift: float = 5.0,
        num_train_timesteps: int = 1000,
        decoupled_time_prob: float = 0.5,
    ) -> None:
        self.train_time_distribution = str(train_time_distribution).strip().lower()
        self.shift = float(shift)
        self.num_train_timesteps = int(num_train_timesteps)
        self.decoupled_time_prob = float(decoupled_time_prob)

    @torch.no_grad()
    def sample_u(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        dist = self.train_time_distribution
        if dist == "uniform":
            u = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
        elif dist == "logitnormal":
            z = torch.randn((batch_size,), device=device, dtype=torch.float32, generator=generator)
            u = torch.sigmoid(z)
        elif dist.startswith("waver_mode_"):
            s = float(dist.split("_")[-1])
            raw = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
            u = 1.0 - raw - s * (torch.cos(math.pi / 2.0 * raw) ** 2 - 1.0 + raw)
            u = u.clamp(1e-5, 1.0 - 1e-5)
        else:
            raise ValueError(f"Unsupported train_time_distribution: {dist!r}")
        return u.to(dtype=dtype)

    def apply_shift(self, u: torch.Tensor) -> torch.Tensor:
        if self.shift == 1.0:
            return u
        return (self.shift * u) / (1.0 + (self.shift - 1.0) * u)

    @torch.no_grad()
    def sample_sigmas(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Sample shifted flow-matching noise levels `sigma in [0, 1]` of shape `(B,)`."""
        u = self.sample_u(batch_size, device=device, dtype=torch.float32, generator=generator)
        sigma = self.apply_shift(u)
        return sigma.to(dtype=dtype)

    @torch.no_grad()
    def sample_decoupled_sigmas(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
        decoupled_prob: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample `(sigma_video, sigma_action)` with decoupled training coverage for 2v4a/2v2a/1v2a.

        With probability `decoupled_prob` (default 0.5), `sigma_video` and `sigma_action` are
        sampled independently; otherwise `sigma_action == sigma_video`.
        """
        prob = self.decoupled_time_prob if decoupled_prob is None else float(decoupled_prob)
        sigma_v = self.sample_sigmas(batch_size, device=device, dtype=dtype, generator=generator)
        if prob <= 0.0:
            return sigma_v, sigma_v.clone()
        sigma_a_indep = self.sample_sigmas(batch_size, device=device, dtype=dtype, generator=generator)
        if prob >= 1.0:
            return sigma_v, sigma_a_indep
        decouple_mask = (
            torch.rand((batch_size,), device=device, generator=generator) < prob
        )
        sigma_a = torch.where(decouple_mask, sigma_a_indep, sigma_v)
        return sigma_v, sigma_a

    def sigma_to_discrete_timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma * float(self.num_train_timesteps)

    @staticmethod
    def _broadcast_sigma(sigma: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return sigma.view(sigma.shape[0], *([1] * (target.ndim - 1))).to(
            device=target.device, dtype=target.dtype
        )

    def interpolate(
        self,
        x0: torch.Tensor,
        eps: torch.Tensor,
        sigma: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(x_t, v_target)` under exact noise-minus-data Rectified Flow convention."""
        s = self._broadcast_sigma(sigma, x0)
        x_t = (1.0 - s) * x0 + s * eps
        v_target = eps - x0
        return x_t, v_target

    def predict_x0(
        self,
        x_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """GR00T 2 Eq. (10): `x0_hat = x_t - sigma * v_pred`."""
        if isinstance(sigma, torch.Tensor):
            s = self._broadcast_sigma(sigma, x_t)
        else:
            s = float(sigma)
        return x_t - s * v_pred

    def predict_eps(
        self,
        x_t: torch.Tensor,
        v_pred: torch.Tensor,
        sigma: Union[float, torch.Tensor],
    ) -> torch.Tensor:
        """GR00T 2 Eq. (10): `eps_hat = x_t + (1 - sigma) * v_pred`."""
        if isinstance(sigma, torch.Tensor):
            s = self._broadcast_sigma(sigma, x_t)
        else:
            s = float(sigma)
        return x_t + (1.0 - s) * v_pred


# ---------------------------------------------------------------------------
# Standalone Pure-PyTorch FlowUniPCMultistepScheduler (Zero `diffusers` dep!)
# ---------------------------------------------------------------------------


@dataclass
class FlowUniPCConfig:
    num_train_timesteps: int = 1000
    solver_order: int = 2
    prediction_type: str = "flow_prediction"
    shift: float = 5.0
    use_dynamic_shifting: bool = False
    thresholding: bool = False
    dynamic_thresholding_ratio: float = 0.995
    sample_max_value: float = 1.0
    predict_x0: bool = True
    solver_type: str = "bh2"
    lower_order_final: bool = True
    disable_corrector: List[int] = field(default_factory=list)
    final_sigmas_type: str = "zero"


@dataclass
class SchedulerOutput:
    prev_sample: torch.Tensor


class FlowUniPCMultistepScheduler:
    """Standalone pure-PyTorch port of NVIDIA Cosmos-Predict2.5 `FlowUniPCMultistepScheduler`.

    Ported from `cosmos_predict2/_src/predict2/models/fm_solvers_unipc.py` with ZERO `diffusers`
    dependency. Uses exact noise-minus-data flow prediction (`x0_pred = sample - sigma_t * v`),
    shifted sigmas (`shift = 5.0`), and log-SNR UniP predictor + UniC corrector updates.
    """

    order: int = 1

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: float = 5.0,
        use_dynamic_shifting: bool = False,
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        sample_max_value: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: Optional[List[int]] = None,
        final_sigmas_type: str = "zero",
    ) -> None:
        if solver_type not in ("bh1", "bh2"):
            if solver_type in ("midpoint", "heun", "logrho"):
                solver_type = "bh2"
            else:
                raise NotImplementedError(f"Unsupported solver_type: {solver_type!r}")

        self.config = FlowUniPCConfig(
            num_train_timesteps=num_train_timesteps,
            solver_order=solver_order,
            prediction_type=prediction_type,
            shift=shift,
            use_dynamic_shifting=use_dynamic_shifting,
            thresholding=thresholding,
            dynamic_thresholding_ratio=dynamic_thresholding_ratio,
            sample_max_value=sample_max_value,
            predict_x0=predict_x0,
            solver_type=solver_type,
            lower_order_final=lower_order_final,
            disable_corrector=list(disable_corrector or []),
            final_sigmas_type=final_sigmas_type,
        )
        self.predict_x0 = predict_x0
        self.num_inference_steps: Optional[int] = None

        alphas = np.linspace(1.0, 1.0 / num_train_timesteps, num_train_timesteps)[::-1].copy()
        sigmas = torch.from_numpy(1.0 - alphas).to(dtype=torch.float32)
        if not use_dynamic_shifting:
            sigmas = shift * sigmas / (1.0 + (shift - 1.0) * sigmas)

        self.sigmas: torch.Tensor = sigmas.to("cpu")
        self.timesteps: torch.Tensor = self.sigmas * num_train_timesteps
        self.sigma_min: float = float(self.sigmas[-1].item())
        self.sigma_max: float = float(self.sigmas[0].item())

        self.model_outputs: List[Optional[torch.Tensor]] = [None] * solver_order
        self.timestep_list: List[Optional[torch.Tensor]] = [None] * solver_order
        self.lower_order_nums: int = 0
        self.this_order: int = 1
        self.disable_corrector: List[int] = list(self.config.disable_corrector)
        self.last_sample: Optional[torch.Tensor] = None
        self._step_index: Optional[int] = None
        self._begin_index: Optional[int] = None

    @property
    def step_index(self) -> Optional[int]:
        return self._step_index

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    @staticmethod
    def time_shift(mu: float, sigma: float, t: np.ndarray) -> np.ndarray:
        return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma)

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: Optional[Union[str, torch.device]] = None,
        sigmas: Optional[Sequence[float]] = None,
        mu: Optional[float] = None,
        shift: Optional[float] = None,
        use_karras_sigma: bool = False,
    ) -> None:
        if self.config.use_dynamic_shifting and mu is None:
            raise ValueError("`mu` is required when `use_dynamic_shifting=True`")

        if use_karras_sigma:
            sigma_max, sigma_min, rho = 200.0, 0.01, 7.0
            grid = np.arange(num_inference_steps + 1) / float(num_inference_steps)
            min_inv = sigma_min ** (1.0 / rho)
            max_inv = sigma_max ** (1.0 / rho)
            s_arr = (max_inv + grid * (min_inv - max_inv)) ** rho
            s_arr = s_arr / (1.0 + s_arr)
            s_arr = s_arr[:-1]
        else:
            if sigmas is None:
                s_arr = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
            else:
                s_arr = np.asarray(sigmas, dtype=np.float64)

            if self.config.use_dynamic_shifting:
                s_arr = self.time_shift(float(mu), 1.0, s_arr)  # type: ignore[arg-type]
            else:
                s_val = self.config.shift if shift is None else float(shift)
                s_arr = s_val * s_arr / (1.0 + (s_val - 1.0) * s_arr)

        if self.config.final_sigmas_type == "zero":
            sigma_last = 0.0
        elif self.config.final_sigmas_type == "sigma_min":
            sigma_last = float(s_arr[-1])
        else:
            raise ValueError(f"Unsupported final_sigmas_type: {self.config.final_sigmas_type!r}")

        timesteps = s_arr * self.config.num_train_timesteps
        sigmas_full = np.concatenate([s_arr, [sigma_last]]).astype(np.float32)

        self.sigmas = torch.from_numpy(sigmas_full).to("cpu")
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.float32)
        self.num_inference_steps = len(timesteps)

        self.model_outputs = [None] * self.config.solver_order
        self.timestep_list = [None] * self.config.solver_order
        self.lower_order_nums = 0
        self.this_order = 1
        self.last_sample = None
        self._step_index = None
        self._begin_index = None

    @staticmethod
    def _sigma_to_alpha_sigma_t(sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return 1.0 - sigma, sigma

    def convert_model_output(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        assert self._step_index is not None
        sigma_t = self.sigmas[self._step_index].to(device=sample.device, dtype=torch.float32)
        if self.config.prediction_type != "flow_prediction":
            raise ValueError(f"Only 'flow_prediction' is supported, got {self.config.prediction_type!r}")
        sample_f = sample.float()
        out_f = model_output.float()
        if self.predict_x0:
            return sample_f - sigma_t * out_f
        return sample_f + (1.0 - sigma_t) * out_f

    def multistep_uni_p_bh_update(
        self,
        sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = sample.float()
        device = x.device

        sigma_next = self.sigmas[self._step_index + 1].to(device=device, dtype=torch.float32)
        sigma_curr = self.sigmas[self._step_index].to(device=device, dtype=torch.float32)

        # Exact analytical limit at sigma_next == 0 (eliminates log(0) / 0*inf hazards!)
        if float(sigma_next.item()) <= 1e-12:
            if self.predict_x0:
                return m0.to(dtype=sample.dtype)
            return (x - sigma_curr * (m0 - x) / (1.0 - sigma_curr).clamp_min(1e-8)).to(dtype=sample.dtype)

        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_next)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_curr)

        lambda_t = torch.log(alpha_t.clamp_min(1e-12)) - torch.log(sigma_t.clamp_min(1e-12))
        lambda_s0 = torch.log(alpha_s0.clamp_min(1e-12)) - torch.log(sigma_s0.clamp_min(1e-12))
        h = lambda_t - lambda_s0

        rks: List[torch.Tensor] = []
        D1s: List[torch.Tensor] = []
        for i in range(1, order):
            si = self._step_index - i
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(
                self.sigmas[si].to(device=device, dtype=torch.float32)
            )
            lambda_si = torch.log(alpha_si.clamp_min(1e-12)) - torch.log(sigma_si.clamp_min(1e-12))
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / rk)

        rks.append(torch.tensor(1.0, device=device, dtype=torch.float32))
        rks_t = torch.stack(rks)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        B_h = hh if self.config.solver_type == "bh1" else torch.expm1(hh)

        R_rows: List[torch.Tensor] = []
        b_vals: List[torch.Tensor] = []
        factorial_i = 1.0
        for i in range(1, order + 1):
            R_rows.append(torch.pow(rks_t, i - 1))
            b_vals.append(h_phi_k * factorial_i / B_h)
            factorial_i *= float(i + 1)
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        R = torch.stack(R_rows)
        b = torch.stack(b_vals)

        if D1s:
            D1s_t = torch.stack(D1s, dim=1)  # [B, K, ...]
            if order == 2:
                rhos_p = torch.tensor([0.5], dtype=torch.float32, device=device)
            else:
                rhos_p = torch.linalg.solve(R[:-1, :-1], b[:-1]).to(device=device, dtype=torch.float32)
            # Contract over K (dim=1) cleanly for arbitrary trailing tensor dims
            view_shape = [1, len(D1s)] + [1] * (x.ndim - 1)
            pred_res = (D1s_t * rhos_p.view(*view_shape)).sum(dim=1)
        else:
            pred_res = torch.zeros_like(x)

        if self.predict_x0:
            x_t = (sigma_t / sigma_s0) * x - alpha_t * h_phi_1 * m0 - alpha_t * B_h * pred_res
        else:
            x_t = (alpha_t / alpha_s0) * x - sigma_t * h_phi_1 * m0 - sigma_t * B_h * pred_res
        return x_t.to(dtype=sample.dtype)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        last_sample: torch.Tensor,
        this_sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = last_sample.float()
        model_t = this_model_output.float()
        device = x.device

        sigma_curr = self.sigmas[self._step_index].to(device=device, dtype=torch.float32)
        sigma_prev = self.sigmas[self._step_index - 1].to(device=device, dtype=torch.float32)
        if float(sigma_curr.item()) <= 1e-12:
            return this_sample

        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_curr)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_prev)

        lambda_t = torch.log(alpha_t.clamp_min(1e-12)) - torch.log(sigma_t.clamp_min(1e-12))
        lambda_s0 = torch.log(alpha_s0.clamp_min(1e-12)) - torch.log(sigma_s0.clamp_min(1e-12))
        h = lambda_t - lambda_s0

        rks: List[torch.Tensor] = []
        D1s: List[torch.Tensor] = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(
                self.sigmas[si].to(device=device, dtype=torch.float32)
            )
            lambda_si = torch.log(alpha_si.clamp_min(1e-12)) - torch.log(sigma_si.clamp_min(1e-12))
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / rk)

        rks.append(torch.tensor(1.0, device=device, dtype=torch.float32))
        rks_t = torch.stack(rks)

        hh = -h if self.predict_x0 else h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        B_h = hh if self.config.solver_type == "bh1" else torch.expm1(hh)

        R_rows: List[torch.Tensor] = []
        b_vals: List[torch.Tensor] = []
        factorial_i = 1.0
        for i in range(1, order + 1):
            R_rows.append(torch.pow(rks_t, i - 1))
            b_vals.append(h_phi_k * factorial_i / B_h)
            factorial_i *= float(i + 1)
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        R = torch.stack(R_rows)
        b = torch.stack(b_vals)

        if order == 1:
            rhos_c = torch.tensor([0.5], dtype=torch.float32, device=device)
        else:
            rhos_c = torch.linalg.solve(R, b).to(device=device, dtype=torch.float32)

        if D1s:
            D1s_t = torch.stack(D1s, dim=1)
            view_shape = [1, len(D1s)] + [1] * (x.ndim - 1)
            corr_res = (D1s_t * rhos_c[:-1].view(*view_shape)).sum(dim=1)
        else:
            corr_res = torch.zeros_like(x)

        D1_t = model_t - m0
        if self.predict_x0:
            x_t = (sigma_t / sigma_s0) * x - alpha_t * h_phi_1 * m0 - alpha_t * B_h * (corr_res + rhos_c[-1] * D1_t)
        else:
            x_t = (alpha_t / alpha_s0) * x - sigma_t * h_phi_1 * m0 - sigma_t * B_h * (corr_res + rhos_c[-1] * D1_t)
        return x_t.to(dtype=this_sample.dtype)

    def _init_step_index(self, timestep: Union[int, float, torch.Tensor]) -> None:
        if self._begin_index is not None:
            self._step_index = self._begin_index
            return
        t_val = float(timestep.item()) if isinstance(timestep, torch.Tensor) else float(timestep)
        diffs = (self.timesteps.float() - t_val).abs()
        self._step_index = int(torch.argmin(diffs).item())

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, float, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[SchedulerOutput, Tuple[torch.Tensor, torch.Tensor]]:
        if self.num_inference_steps is None:
            raise ValueError("Call `set_timesteps(...)` before calling `step(...)`")

        if self._step_index is None:
            self._init_step_index(timestep)
        assert self._step_index is not None

        use_corrector = (
            self._step_index > 0
            and (self._step_index - 1) not in self.disable_corrector
            and self.last_sample is not None
        )

        model_output_convert = self.convert_model_output(model_output, sample=sample)

        if use_corrector and self.last_sample is not None:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        for i in range(self.config.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]

        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = (
            timestep
            if isinstance(timestep, torch.Tensor)
            else torch.tensor(float(timestep), device=sample.device)
        )

        if self.config.lower_order_final:
            this_order = min(self.config.solver_order, len(self.timesteps) - self._step_index)
        else:
            this_order = self.config.solver_order
        self.this_order = max(1, min(this_order, self.lower_order_nums + 1))

        self.last_sample = sample
        prev_sample = self.multistep_uni_p_bh_update(sample=sample, order=self.this_order)

        if self.lower_order_nums < self.config.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1

        if not return_dict:
            return (prev_sample, model_output_convert)
        return SchedulerOutput(prev_sample=prev_sample)

    def __len__(self) -> int:
        return self.config.num_train_timesteps
