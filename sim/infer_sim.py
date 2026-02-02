import logging
import time
from dataclasses import dataclass
from typing import Any

import mujoco
import mujoco_viewer
import numpy as np
import torch

from robojudo.environment import Environment, env_registry
from robojudo.environment.env_cfgs import MujocoEnvCfg
from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.utils.util_func import quat_rotate_inverse_np, quatToEuler

logger = logging.getLogger(__name__)


# ============================================================
# Minimal policy config loader (reads your g1.yaml)
# ============================================================
@dataclass
class PolicyCfg:
    policy_path: str
    history_length: int

    default_joint_pos: np.ndarray
    num_actions: int
    num_obs: int

    ang_vel_scale: float
    dof_pos_scale: float
    dof_vel_scale: float
    action_scale: float


def load_policy_cfg(yaml_path: str) -> PolicyCfg:
    try:
        import yaml
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required to load g1.yaml. Install with: pip install pyyaml"
        ) from e

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    # Only extract what inference needs
    num_actions = int(cfg["num_actions"])
    num_obs = int(cfg["num_obs"])
    hist = int(cfg.get("history_length", 1))

    default_joint_pos = np.asarray(cfg["default_joint_pos"], dtype=np.float32)
    if default_joint_pos.shape[0] != num_actions:
        raise ValueError(
            f"default_joint_pos length {default_joint_pos.shape[0]} != num_actions {num_actions}"
        )

    return PolicyCfg(
        policy_path=str(cfg["policy_path"]),
        history_length=hist,
        default_joint_pos=default_joint_pos,
        num_actions=num_actions,
        num_obs=num_obs,
        ang_vel_scale=float(cfg.get("ang_vel_scale", 1.0)),
        dof_pos_scale=float(cfg.get("dof_pos_scale", 1.0)),
        dof_vel_scale=float(cfg.get("dof_vel_scale", 1.0)),
        action_scale=float(cfg.get("action_scale", 0.25)),
    )


# ============================================================
# Policy inference (extracted core)
# ============================================================
class PolicyInference:
    def __init__(self, cfg: PolicyCfg):
        self.cfg = cfg

        self.policy = torch.jit.load(cfg.policy_path).eval()

        self.action = np.zeros(cfg.num_actions, dtype=np.float32)
        self.current_obs = np.zeros(cfg.num_obs, dtype=np.float32)
        self.obs_history = np.zeros((cfg.history_length, cfg.num_obs), dtype=np.float32)

        self.first_run = True

        # Warm-up
        for _ in range(50):
            obs = self.obs_history.reshape(1, -1).astype(np.float32)
            with torch.inference_mode():
                self.policy(torch.from_numpy(obs))

    def step(
        self,
        *,
        ang_vel: np.ndarray,              # (3,)
        gravity_orientation: np.ndarray,  # (3,)
        command: np.ndarray,              # (3,)
        joint_pos: np.ndarray,            # (num_actions,)
        joint_vel: np.ndarray,            # (num_actions,)
    ):
        cfg = self.cfg
        na = cfg.num_actions

        # Build obs (matches your Unitree code layout)
        self.current_obs[:3] = ang_vel.astype(np.float32) * cfg.ang_vel_scale
        self.current_obs[3:6] = gravity_orientation.astype(np.float32)
        self.current_obs[6:9] = command.astype(np.float32)

        self.current_obs[9 : 9 + na] = (
            (joint_pos.astype(np.float32) - cfg.default_joint_pos) * cfg.dof_pos_scale
        )
        self.current_obs[9 + na : 9 + 2 * na] = joint_vel.astype(np.float32) * cfg.dof_vel_scale
        self.current_obs[9 + 2 * na : 9 + 3 * na] = self.action

        # History
        if self.first_run:
            self.obs_history[:] = self.current_obs
            self.first_run = False
        else:
            self.obs_history[:-1] = self.obs_history[1:]
            self.obs_history[-1] = self.current_obs

        obs = self.obs_history.reshape(1, -1).astype(np.float32)

        # Forward
        with torch.inference_mode():
            out = self.policy(torch.from_numpy(obs))
            out = torch.clamp(out, -100, 100)

        self.action = out.cpu().numpy().squeeze().astype(np.float32)
        #self.action[:] = 0.0

        # Convert action -> target joint pos
        target_joint_pos = cfg.default_joint_pos + self.action * cfg.action_scale
        return self.action, target_joint_pos.astype(np.float32)


@env_registry.register
class MujocoEnv(Environment):
    cfg_env: MujocoEnvCfg

    def __init__(self, cfg_env: MujocoEnvCfg, device="cpu"):
        super().__init__(cfg_env=cfg_env, device=device)

        self.sim_duration = cfg_env.sim_duration
        self.sim_dt = cfg_env.sim_dt
        self.sim_decimation = cfg_env.sim_decimation
        self.control_dt = self.sim_dt * self.sim_decimation

        self.model = mujoco.MjModel.from_xml_path("g1_body29.xml")  # pyright: ignore[reportAttributeAccessIssue]
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)  # pyright: ignore[reportAttributeAccessIssue]
        mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]

        self.viewer = mujoco_viewer.MujocoViewer(
            self.model,
            self.data,
            width=1200,
            height=900,
            hide_menus=True,
        )
        self.viewer.cam.distance = 3.0
        self.viewer.cam.elevation = -10.0
        self.viewer.cam.azimuth = 180.0

        if cfg_env.visualize_extras:
            self.visualizer = MujocoVisualizer(self.viewer)
        else:
            self.visualizer = None

        self.last_time = time.time()

        # --------------------------------------------------
        # Policy inference integration
        # --------------------------------------------------
        # Your g1.yaml (same as Unitree deploy side)
        self.policy_cfg = load_policy_cfg("g1_sim.yaml")
        if self.policy_cfg.num_actions != self.num_dofs:
            raise ValueError(
                f"Policy num_actions={self.policy_cfg.num_actions} but env num_dofs={self.num_dofs}. "
                "Fix DOF count or point to the correct xml/yaml."
            )
        self.policy = PolicyInference(self.policy_cfg)

        # command: [lin_vel_x, lin_vel_y, ang_vel_z]
        self.command = np.zeros(3, dtype=np.float32)

        # --------------------------------------------------
        # Actuator / DOF / qpos-qvel mapping  ⭐⭐⭐
        # --------------------------------------------------
        # --------------------------------------------------
        # Correct actuator → joint → qpos / qvel mapping
        # (Robust for MuJoCo Python bindings)
        # --------------------------------------------------

        self.act_jnt = []
        self.act_qposadr = []
        self.act_dofadr = []

        print("=== Actuator → Joint mapping (NAME-BASED, FINAL) ===")

        for i in range(self.model.nu):
            # actuator name (same as joint name in your XML)
            act_name = self.model.actuator(i).name

            # joint id by name (C-API, always exists)
            jid = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                act_name,
            )

            if jid < 0:
                raise RuntimeError(f"Cannot find joint named '{act_name}'")

            self.act_jnt.append(jid)
            self.act_qposadr.append(self.model.jnt_qposadr[jid])
            self.act_dofadr.append(self.model.jnt_dofadr[jid])

            print(f"{i:02d}: {act_name}")

        self.act_jnt = np.asarray(self.act_jnt, dtype=np.int32)
        self.act_qposadr = np.asarray(self.act_qposadr, dtype=np.int32)
        self.act_dofadr = np.asarray(self.act_dofadr, dtype=np.int32)


        self.update()  # get initial state

    def reborn(self, init_qpos=None):
        if init_qpos is not None:
            self.data.qpos[0:7] = init_qpos
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # pyright: ignore[reportAttributeAccessIssue]
        mujoco.mj_forward(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]

    def reset(self):
        if self.born_place_align:  # TODO: merge
            self.born_place_align = False  # disable during reset
            self.update()
            self.born_place_align = True  # enable after reset
            self.set_born_place()
            self.update()

    def set_gains(self, stiffness, damping):
        assert len(stiffness) == self.num_dofs and len(damping) == self.num_dofs
        self.stiffness = np.asarray(stiffness, dtype=np.float32)
        self.damping = np.asarray(damping, dtype=np.float32)

    def self_check(self):
        pass

    def set_born_place(self, quat: np.ndarray | None = None, pos: np.ndarray | None = None):
        quat_ = self.base_quat if quat is None else quat
        pos_ = self.base_pos if pos is None else pos
        super().set_born_place(quat_, pos_)

    def update(self, simple=False):  # TODO: clean sensors in xml
        """simple: only update dof pos & vel"""
        dof_pos = self.data.qpos[self.act_qposadr].astype(np.float32)
        dof_vel = self.data.qvel[self.act_dofadr].astype(np.float32)

        self._dof_pos = dof_pos.copy()
        self._dof_vel = dof_vel.copy()

        if simple:
            return

        quat = self.data.qpos.astype(np.float32)[3:7][[1, 2, 3, 0]]  # xyzw
        ang_vel = self.data.qvel.astype(np.float32)[3:6]
        base_pos = self.data.qpos.astype(np.float32)[:3]
        lin_vel = self.data.qvel.astype(np.float32)[0:3]

        if self.born_place_align:
            quat, base_pos = self.base_align.align_transform(quat, base_pos)

        lin_vel = quat_rotate_inverse_np(quat, lin_vel)
        rpy = quatToEuler(quat)

        self._base_rpy = rpy.copy()
        self._base_quat = quat.copy()
        self._base_ang_vel = ang_vel.copy()

        self._base_pos = base_pos.copy()
        self._base_lin_vel = lin_vel.copy()

        if self.update_with_fk:
            fk_info = self.fk()
            self._fk_info = fk_info.copy()
            self._torso_ang_vel = fk_info[self._torso_name]["ang_vel"]
            self._torso_quat = fk_info[self._torso_name]["quat"]
            self._torso_pos = fk_info[self._torso_name]["pos"]

    # ----------------------------
    # Policy observation builder
    # ----------------------------
    def _get_policy_obs(self):
        # Base angular velocity (already in base frame inside your update pipeline)
        ang_vel = self._base_ang_vel.astype(np.float32)

        # Gravity orientation: R^T * [0,0,-1] in base frame (same convention commonly used)
        gravity_orientation = quat_rotate_inverse_np(
            self._base_quat.astype(np.float32),
            np.array([0.0, 0.0, -1.0], dtype=np.float32),
        )

        joint_pos = self._dof_pos.astype(np.float32)
        joint_vel = self._dof_vel.astype(np.float32)
        command = self.command.astype(np.float32)

        return ang_vel, gravity_orientation, command, joint_pos, joint_vel

    def step(self, pd_target, hand_pose=None):
        assert len(pd_target) == self.num_dofs, "pd_target len should be num_dofs of env"

        if hand_pose is not None:
            logger.info("Hand pose-->", hand_pose)

        self.viewer.cam.lookat = self.data.qpos.astype(np.float32)[:3]
        if self.viewer.is_alive:
            self.viewer.render()

        for _ in range(self.sim_decimation):
            torque = (pd_target - self.dof_pos) * self.stiffness - self.dof_vel * self.damping
            torque = np.clip(torque, -self.torque_limits, self.torque_limits)

            self.data.ctrl = torque
            mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
            self.update(simple=True)

        self.update(simple=False)

    # ----------------------------
    # Policy-driven step
    # ----------------------------
    def step_policy(self):
        ang_vel, grav, cmd, q, dq = self._get_policy_obs()

        _, q_target = self.policy.step(
            ang_vel=ang_vel,
            gravity_orientation=grav,
            command=cmd,
            joint_pos=q,
            joint_vel=dq,
        )

        # Feed target into your PD controller
        self.step(q_target)

    def shutdown(self):
        self.viewer.close()


if __name__ == "__main__":
    from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg

    mujoco_env = MujocoEnv(cfg_env=G1MujocoEnvCfg())
    mujoco_env.viewer._paused = False

    # Start safe: zero command (stand)
    mujoco_env.command[:] = [0.0, 0.0, 0.0]

    # (Optional) after a few seconds, try small forward command:
    # time.sleep(2.0)
    # mujoco_env.command[:] = [0.2, 0.0, 0.0]

    try:
        while True:
            mujoco_env.step_policy()
            time.sleep(mujoco_env.control_dt)
    finally:
        mujoco_env.shutdown()
