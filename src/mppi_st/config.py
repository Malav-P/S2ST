from dataclasses import dataclass


@dataclass(frozen=True)
class MPPIConfig:
    K: int = 512              # number of rollout samples
    T: int = 20               # planning horizon (timesteps)
    dt: float = 1.0           # seconds per timestep (unused in trajectory-space MPPI)
    sigma: float = 0.05       # noise std dev in ambient R³ (radians scale)
    lambda_mppi: float = 1.0  # MPPI temperature (lower = more greedy)
    lambda_vis: float = 5.0   # visibility reward weight (used when visibility is added)
