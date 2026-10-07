"""Text-conditioned HW1 rollouts from explicit LIBERO simulator states."""
from collections import deque

import numpy as np
import torch


def reset_to_state(env, initial_state):
    """Reset once, then retain the observations produced by restoring the state."""
    env.reset()
    return env.set_init_state(initial_state)


def stack_history(history):
    # The training buffer uses 't h w c -> h w (c t)', oldest frame first.
    frames = np.stack(history)
    return frames.transpose(1, 2, 3, 0).reshape(*frames.shape[1:3], -1)


def camera_image(obs):
    # Match the cached demonstration orientation: flip both image axes.
    return np.asarray(obs['agentview_image'])[::-1, ::-1].copy()


def pose_from_observation(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate((obs['robot0_eef_pos'],
                           quat2axisangle(obs['robot0_eef_quat'].copy()),
                           obs['robot0_gripper_qpos'][:1])).astype(np.float32)


def text_tokens(model, instruction, tokenizer=None, text_model=None):
    cfg = model._cfg
    if not cfg.dataset.encode_with_t5:
        return model.encode_text_goal(instruction)
    # Match the buffer's fixed token length and zero padding exactly.
    ids = tokenizer(instruction, return_tensors='pt').input_ids.to(next(text_model.parameters()).device)
    embedding = text_model.encoder(ids).last_hidden_state
    result = embedding.new_zeros((1, cfg.max_block_size, cfg.n_embd))
    n = min(cfg.max_block_size, embedding.shape[1])
    result[:, :n] = embedding[:, :n]
    return result.to(cfg.device)


@torch.no_grad()
def rollout(model, env, initial_state, instruction, *, horizon=400,
            tokenizer=None, text_model=None, record_video=False):
    """Execute LIBERO actions, with text-only goals and no input noise.

    RGB is rotated 180 degrees to match the cached demonstration images.
    Task matching alone cannot establish source-scene/state provenance.
    """
    cfg = model._cfg
    was_training = model.training
    model.eval()
    try:
        obs = reset_to_state(env, initial_state)
        model.reset()
        image = camera_image(obs)
        history = deque([image.copy() for _ in range(cfg.policy.obs_stacking)],
                        maxlen=cfg.policy.obs_stacking)
        goal = torch.as_tensor(model.preprocess_goal_image(np.zeros_like(image)),
                               device=cfg.device, dtype=torch.float32).unsqueeze(0)
        text = text_tokens(model, instruction, tokenizer, text_model)
        previous = np.zeros(cfg.action_dim, dtype=np.float32)
        frames, total_reward, steps = [], 0., 0
        success = bool(env.check_success())
        done = False
        while steps < horizon and not success and not done:
            state = torch.as_tensor(model.preprocess_state(stack_history(history)),
                                    device=cfg.device, dtype=torch.float32).unsqueeze(0)
            pose = torch.as_tensor(pose_from_observation(obs), device=cfg.device).unsqueeze(0)
            prev = torch.as_tensor(previous, device=cfg.device).unsqueeze(0)
            logits, _ = model(state, text, goal, pose=model.encode_pose(pose),
                              last_action=model.encode_action(prev), mask_=True)
            actions = model.decode_action(logits)[0].reshape(-1, cfg.action_dim).cpu().numpy()
            if not np.isfinite(actions).all():
                raise ValueError('Policy produced non-finite actions')
            for action in actions:
                # The training dataset stores gripper openness in [0, 1].
                # LIBERO uses -1=open, +1=close (see libero_dataset_transform).
                env_action = action.copy()
                env_action[-1] = 1. - 2.*np.clip(action[-1], 0., 1.)
                obs, reward, done, _ = env.step(env_action.tolist())
                previous = action.copy()  # Last executed action, including inside chunks.
                image = camera_image(obs)
                history.append(image)
                if record_video:
                    frames.append(image)
                total_reward += float(reward)
                steps += 1
                success = bool(env.check_success())
                if done or success or steps >= horizon:
                    break
        return {'success': success, 'steps': steps, 'return': total_reward}, frames
    finally:
        model.train(was_training)
