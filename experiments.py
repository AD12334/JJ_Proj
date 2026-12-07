"""
Train every experiment from RL_project.ipynb in parallel, one process per run, all sharing the GPU.

Runs (all use the notebook's settings: 5M steps / 30,000 episodes cap, same seed, same exploration schedule):
- baseline      two networks (online + target network, Double DQN), with the -1 penalty for losing a life
- aggressive    same as baseline but rewarded to attack: no death penalty, small penalty every step so hiding costs points
- one_network   a single network, the same network calculates its own targets (no target network)
- random        only makes random moves and never learns, the score to beat; runs for the same 5M steps

Install:
    pip install "gymnasium[atari,other]" pygame matplotlib "tensorflow[and-cuda]"

Usage:
    python experiments.py                              # all runs
    python experiments.py --runs baseline aggressive   # just some of them

Output goes to runs/experiment_<timestamp>/<run name>/, plus a comparison plot and summary for all runs.
"""
import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import pickle
import subprocess
import traceback
from collections import deque
from datetime import datetime

import numpy as np

# shared settings, the same as the notebook
BASE = dict(
    seed=42,
    epochs=30_000,             # max episodes; training stops at epochs or max_steps, whichever comes first
    max_steps=5_000_000,       # agent steps (x3 frame skip = 15M frames)
    # skip 3 instead of the usual 4: in Space Invaders the lasers blink, and with 4 they can be invisible (Nature DQN used 3 for this game)
    frame_skip=3,
    epsilon=1.0,
    epsilon_min=0.01,
    exploration_steps=1_000_000,   # epsilon decays from epsilon to epsilon_min over the first 1M steps
    threshold=3000,            # stop early if the 100-episode mean reaches this
    lr=0.0000625,              # 6.25e-5, the standard Adam learning rate for long DQN runs
    gamma=0.99,
    buffer_size=500_000,       # ~17.5 GB of CPU RAM per run (uint8 frames)
    batch_size=32,
    learning_starts=50_000,    # fill the buffer with this many steps before training
    train_freq=4,              # one gradient update every 4 steps
    target_update=8_000,       # steps between target network syncs
    save_every=500_000,        # steps between model checkpoints
    video_every=1000,          # record a training video every this many episodes
    target_network=True,       # two networks: online + target
    double_dqn=True,           # online network picks the next action, target network evaluates it
    learn=True,                # False = only random moves, no network training
    death_penalty=1.0,         # subtracted from the reward when a life is lost
    step_penalty=0.0,          # subtracted from the reward on every step
    eval_episodes=10,
)

# each run only lists what it changes from BASE
RUNS = {
    "baseline": {},
    # the death penalty made the agent "play like a wuss" and hide in the bunkers,
    # so remove it and make every step cost a little, the agent has to kill aliens quickly to come out ahead
    "aggressive": dict(death_penalty=0.0, step_penalty=0.01),
    # one network: Q(s', a') for the target comes from the network being trained (Double DQN needs two networks)
    "one_network": dict(target_network=False, double_dqn=False),
    # epsilon stays at 1.0 so every move is random, nothing is stored or trained
    "random": dict(learn=False, epsilon=1.0, epsilon_min=1.0, buffer_size=1),
}


def combine_images(img1, img2, m=4):
    img1, img2 = np.squeeze(img1), np.squeeze(img2)
    if img1.ndim == 3 and img1.shape[2] == m:                     # existing stack (H, W, m)
        im = np.append(img1[:, :, 1:], img2[:, :, None], axis=2)  # drop oldest, add newest
    else:                                                         # first frame (H, W)
        im = np.stack([img1] * m, axis=2)
    return np.expand_dims(im, 0).astype(np.float32)               # (1, H, W, m), kept on the CPU


class ReplayBuffer:
    """Pre-allocated numpy ring buffer. Much faster to sample from than a deque at this size,
    and only stores the newest frame of next_state (the other 3 frames are already in state)."""
    def __init__(self, capacity, height, width, channels):
        self.capacity = capacity
        self.states = np.zeros((capacity, height, width, channels), dtype=np.uint8)
        self.next_frames = np.zeros((capacity, height, width), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.idx = 0
        self.size = 0

    def __len__(self):
        return self.size

    def append(self, state, action, reward, next_state, done):
        self.states[self.idx] = state[0]
        self.next_frames[self.idx] = next_state[0, :, :, -1]
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.dones[self.idx] = done
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        states = self.states[idx]
        next_states = np.concatenate([states[..., 1:], self.next_frames[idx][..., None]], axis=-1)
        # frames are stored as uint8, convert back to float32 in [0, 1]
        return (states.astype(np.float32) / 255, self.actions[idx], self.rewards[idx],
                next_states.astype(np.float32) / 255, self.dones[idx])


def make_env(frame_skip, video_folder=None, name_prefix=None, episode_trigger=None):
    import gymnasium as gym
    import ale_py
    from gymnasium.wrappers import RecordVideo, AtariPreprocessing
    gym.register_envs(ale_py)
    # frameskip=1 here because AtariPreprocessing does the frame skipping (it raises an error if both skip)
    env = gym.make("ALE/SpaceInvaders-v5", frameskip=1, render_mode="rgb_array")
    env = AtariPreprocessing(env, frame_skip=frame_skip, screen_size=84, grayscale_obs=True, scale_obs=True)
    if video_folder:
        env = RecordVideo(env, video_folder=video_folder, name_prefix=name_prefix,
                          episode_trigger=episode_trigger)
    return env


def run_experiment(name, cfg, run_dir):
    """Runs in its own process, so TensorFlow is only imported here and each run gets its own GPU context."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    os.makedirs(f"{run_dir}/checkpoints", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s  [{name}]  %(message)s",
        handlers=[logging.FileHandler(f"{run_dir}/train.log"),   # to file
                  logging.StreamHandler()],                       # and still to the terminal
    )
    log = logging.getLogger("dqn")

    # make sure this run is on the NVIDIA GPU, not silently on the CPU
    gpus = tf.config.list_physical_devices('GPU')
    assert gpus, "No NVIDIA GPU visible to TensorFlow - install tensorflow[and-cuda] and check CUDA_VISIBLE_DEVICES"
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)  # only take GPU memory as it is needed, so the runs can share
    y = tf.matmul(tf.random.normal((256, 256)), tf.random.normal((256, 256)))
    assert "GPU" in y.device, "TensorFlow is running on the CPU, not the GPU"
    log.info(f"Using {tf.config.experimental.get_device_details(gpus[0]).get('device_name')} ({y.device})")

    np.random.seed(cfg["seed"])
    cfg = dict(cfg, epsilon_decay=(cfg["epsilon_min"] / cfg["epsilon"]) ** (1 / cfg["exploration_steps"]))
    with open(f"{run_dir}/config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    log.info(f"Config: {cfg}")

    class DQN:
        def __init__(self, env, height=84, width=84, channels=4, action_size=6):
            self.env = env
            self.action_size = action_size
            self.epsilon = cfg["epsilon"]
            self.memory = ReplayBuffer(cfg["buffer_size"], height, width, channels)
            self.gamma = cfg["gamma"]
            self.model = self.build_model(height, width, channels, action_size)
            # with one network the targets come from the network being trained
            self.model_target = self.build_target_model() if cfg["target_network"] else self.model
            self.optimizer = self.model.optimizer
            self.optimizer.build(self.model.trainable_variables)
            self.loss_fn = tf.keras.losses.Huber()

        def build_model(self, height, width, channels, action_size):
            tf.random.set_seed(cfg["seed"])  # same starting weights for every run
            model = tf.keras.Sequential([
                layers.Input(shape=(height, width, channels)),
                layers.Conv2D(32, kernel_size=8, strides=4, activation='elu', padding='valid'),
                layers.Conv2D(64, kernel_size=4, strides=2, activation='elu', padding='valid'),
                layers.Conv2D(64, kernel_size=3, strides=1, activation='elu', padding='valid'),
                layers.Flatten(),
                layers.Dense(512, activation="elu"),
                layers.Dense(action_size, activation='linear')
            ])
            # epsilon=1.5e-4 and gradient clipping are the standard Adam settings for DQN (Dopamine/Rainbow)
            model.compile(loss=tf.keras.losses.Huber(),
                          optimizer=optimizers.Adam(learning_rate=cfg["lr"], epsilon=1.5e-4, clipnorm=10.0))
            return model

        def build_target_model(self):
            target = models.clone_model(self.model)
            target.set_weights(self.model.get_weights())
            return target

        @tf.function
        def q_values(self, state):
            return self.model(state, training=False)

        def choose_action(self, state, epsilon=None): #epsilon is the probability of exploring a random action
            if epsilon is None:
                epsilon = self.epsilon
            if np.random.rand() < epsilon:
                return np.random.randint(self.action_size)  # random action
            return self.q_values(state)[0].numpy().argmax()  # optimal action according to the DQN

        @tf.function
        def train_step(self, states, actions, rewards, next_states, dones):
            q_next_all = self.model_target(next_states, training=False)
            if cfg["double_dqn"]:
                # Double DQN: online network picks the next action, target network evaluates it
                next_actions = tf.argmax(self.model(next_states, training=False), axis=1, output_type=tf.int32)
                q_next = tf.gather(q_next_all, next_actions, batch_dims=1)
            else:
                q_next = tf.reduce_max(q_next_all, axis=1)
            # targets are worked out outside the tape, so no gradient flows through them even with one network
            targets = rewards + (1 - dones) * self.gamma * q_next
            with tf.GradientTape() as tape:
                q = tf.gather(self.model(states, training=True), actions, batch_dims=1)
                loss = self.loss_fn(targets, q)
            # backpropagation
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
            return loss

        @staticmethod
        def to_uint8(state):
            return np.round(np.asarray(state) * 255).astype(np.uint8)

        def train(self):
            scores = deque(maxlen=100)
            avg_scores = []
            step, e = 0, 0
            best_mean = -np.inf
            csv_file = open(f"{run_dir}/episodes.csv", "w", newline="")
            writer = csv.writer(csv_file)
            writer.writerow(["episode", "total_steps", "episode_steps", "reward",
                             "mean_100", "epsilon", "mean_loss"])
            try:
                for e in range(cfg["epochs"]):
                    obs, info = self.env.reset(seed=cfg["seed"] if e == 0 else None)
                    state = combine_images(obs, obs)
                    lives = info["lives"]
                    done = False
                    i = 0
                    losses, ep_steps = [], 0
                    while not done:
                        action = self.choose_action(state)
                        next_obs, reward, terminated, truncated, info = self.env.step(action)
                        done = terminated or truncated
                        next_state = combine_images(state, next_obs)
                        # we only remember the sign of the score, then apply this run's reward shaping
                        life_lost = info["lives"] < lives
                        lives = info["lives"]
                        shaped_reward = (np.sign(reward) - cfg["death_penalty"] * life_lost
                                         - cfg["step_penalty"])
                        # store terminated instead of done, a time-limit cut-off is not a real end state
                        if cfg["learn"]:
                            self.memory.append(self.to_uint8(state), action, shaped_reward,
                                               self.to_uint8(next_state), terminated)
                        state = next_state
                        self.epsilon = max(cfg["epsilon_min"], cfg["epsilon_decay"] * self.epsilon)
                        i += reward    # the real game score, so runs with different reward shaping can be compared
                        step += 1
                        ep_steps += 1
                        if cfg["learn"] and step > cfg["learning_starts"] and step % cfg["train_freq"] == 0:
                            losses.append(float(self.train_step(*self.memory.sample(cfg["batch_size"]))))
                        if cfg["learn"] and cfg["target_network"] and step % cfg["target_update"] == 0:
                            self.model_target.set_weights(self.model.get_weights())
                        if cfg["learn"] and step % cfg["save_every"] == 0:
                            self.model.save(f"{run_dir}/checkpoints/step{step}.keras") # periodic checkpoint

                    #while loop finished
                    scores.append(i)
                    mean_score = np.mean(scores)
                    avg_scores.append(mean_score)
                    mean_loss = np.mean(losses) if losses else ""
                    writer.writerow([e, step, ep_steps, i, mean_score, self.epsilon, mean_loss])
                    csv_file.flush()                       # so the file is up to date if the run crashes
                    log.info(f"ep {e}  steps {step}  reward {i:.0f}  mean100 {mean_score:.1f}  "
                             f"eps {self.epsilon:.3f}  loss {mean_loss}")
                    # only compare full 100-episode means, a mean over the first few episodes is just noise
                    if len(scores) == scores.maxlen and mean_score > best_mean and step > cfg["learning_starts"]:
                        best_mean = mean_score
                        if cfg["learn"]:
                            self.model.save(f"{run_dir}/best.keras")
                    if len(scores) == scores.maxlen and mean_score >= cfg["threshold"]:
                        log.info(f"Solved after {e + 1} episodes")
                        break
                    if cfg["max_steps"] and step >= cfg["max_steps"]:
                        log.info(f"Reached {cfg['max_steps']} steps after {e + 1} episodes")
                        break
            finally:
                # runs on a normal finish, a crash or a KeyboardInterrupt, so the latest model is never lost
                csv_file.close()
                self.model.save(f"{run_dir}/final.keras")
                with open(f"{run_dir}/history.pkl", "wb") as f:
                    pickle.dump({"avg_scores": avg_scores}, f) #write results to file
                log.info(f"Saved final model after {step} steps ({e + 1} episodes)")
            return avg_scores, step, best_mean

    train_env = make_env(cfg["frame_skip"], f"{run_dir}/videos/training", name,
                         lambda ep: ep % cfg["video_every"] == 0)
    # action_space.n is a numpy int64, Keras Dense only accepts a plain Python int
    dqn = DQN(train_env, action_size=int(train_env.action_space.n))
    avg_scores, steps, best_mean = dqn.train()
    train_env.close()   # flushes the last video to disk

    eval_env = make_env(cfg["frame_skip"], f"{run_dir}/videos/eval", f"{name}_trained", lambda ep: ep < 3)
    eval_epsilon = 0.05 if cfg["learn"] else 1.0   # standard eval epsilon, avoids getting stuck; random run stays random
    eval_scores = []
    for ep in range(cfg["eval_episodes"]):
        obs, info = eval_env.reset()
        state = combine_images(obs, obs)
        done, total = False, 0
        while not done:
            action = dqn.choose_action(state, epsilon=eval_epsilon)
            obs, reward, terminated, truncated, info = eval_env.step(action)
            state = combine_images(state, obs)
            total += reward
            done = terminated or truncated
        eval_scores.append(total)
        log.info(f"Eval episode {ep}: score {total}")
    eval_env.close()

    summary = {"run": name, "episodes": len(avg_scores), "steps": steps,
               "final_mean100": float(avg_scores[-1]) if avg_scores else None,
               "best_mean100": None if best_mean == -np.inf else float(best_mean),
               "eval_mean": float(np.mean(eval_scores)), "eval_std": float(np.std(eval_scores)),
               "eval_scores": eval_scores}
    with open(f"{run_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Mean eval score over {cfg['eval_episodes']} episodes: {summary['eval_mean']:.1f}")


def worker(name, cfg, run_dir):
    try:
        run_experiment(name, cfg, run_dir)
    except BaseException:
        os.makedirs(run_dir, exist_ok=True)
        with open(f"{run_dir}/error.txt", "w") as f:
            f.write(traceback.format_exc())
        raise


def check_ram(names):
    need = sum(RUNS_CFG[n]["buffer_size"] for n in names) * 84 * 84 * 5 / 1e9   # 4 stacked frames + 1 next frame
    try:
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (ValueError, OSError, AttributeError):   # not available on Windows
        print(f"Replay buffers will need ~{need:.0f} GB of RAM")
        return
    print(f"Replay buffers will need ~{need:.0f} GB of RAM, {free:.0f} GB free")
    if need > free * 0.9:
        print("WARNING: not enough free RAM for every replay buffer, lower buffer_size in BASE or run fewer at once")


def plot_comparison(exp_dir, names):
    import matplotlib
    matplotlib.use("Agg")  # no display on the server
    import matplotlib.pyplot as plt

    fig, (ax_steps, ax_eps) = plt.subplots(1, 2, figsize=(14, 5))
    for name in names:
        path = f"{exp_dir}/{name}/episodes.csv"
        if not os.path.exists(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        steps = [int(r["total_steps"]) for r in rows]
        episodes = [int(r["episode"]) for r in rows]
        mean100 = [float(r["mean_100"]) for r in rows]
        ax_steps.plot(steps, mean100, label=name)
        ax_eps.plot(episodes, mean100, label=name)
    ax_steps.set_xlabel("Steps")
    ax_eps.set_xlabel("Episode")
    for ax in (ax_steps, ax_eps):
        ax.set_ylabel("Avg score (last 100 episodes)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{exp_dir}/comparison.png", dpi=150)

    summaries = []
    for name in names:
        path = f"{exp_dir}/{name}/summary.json"
        if os.path.exists(path):
            with open(path) as f:
                summaries.append(json.load(f))
    with open(f"{exp_dir}/summary.json", "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\n{'run':<14}{'episodes':>10}{'steps':>12}{'best mean100':>14}{'eval mean':>11}")
    for s in summaries:
        best = f"{s['best_mean100']:.1f}" if s["best_mean100"] is not None else "-"
        print(f"{s['run']:<14}{s['episodes']:>10}{s['steps']:>12}{best:>14}{s['eval_mean']:>11.1f}")


RUNS_CFG = {name: {**BASE, **changes} for name, changes in RUNS.items()}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS))
    args = parser.parse_args()

    try:
        print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)  # driver, CUDA version, GPU memory
    except FileNotFoundError:
        raise SystemExit("nvidia-smi not found - NVIDIA driver is not installed on this machine")
    check_ram(args.runs)

    exp_dir = f"runs/experiment_{datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Writing results to {exp_dir}")

    # spawn so every run starts a fresh process with its own TensorFlow/CUDA state
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(name, RUNS_CFG[name], f"{exp_dir}/{name}"), name=name)
             for name in args.runs]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        # Ctrl+C reaches every child too, each one saves final.keras before stopping
        for p in procs:
            p.join()

    for p in procs:
        print(f"{p.name}: {'finished' if p.exitcode == 0 else f'FAILED (exit code {p.exitcode}), see error.txt'}")
    plot_comparison(exp_dir, args.runs)
