import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim

from collections import deque

SEQ_LEN = 8
STATE_SIZE = 24
ACTION_SIZE = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


class DQNAgent:
    def __init__(self, state_size, action_size, lr=1e-3, gamma=0.9):
        self.action_size = action_size
        self.memory = deque(maxlen=20000)
        self.gamma = gamma
        self.epsilon, self.epsilon_min, self.epsilon_decay = 1.0, 0.05, 0.985  # giảm theo EPISODE
        self.target_sync = 200       # đồng bộ target network sau mỗi 200 lần cập nhật
        self.updates = 0

        def make():
            return nn.Sequential(nn.Linear(state_size, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, action_size))
        self.model, self.target = make(), make()
        self.target.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    def act(self, state, valid_actions, greedy=False):
        if not greedy and np.random.rand() < self.epsilon:
            return random.choice(valid_actions)
        with torch.no_grad():
            q = self.model(torch.from_numpy(state).float().unsqueeze(0))[0]
        return valid_actions[int(torch.argmax(q[valid_actions]))]

    def remember(self, s, a, r, ns, d):
        self.memory.append((s, a, r, ns, d))

    def replay(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        s, a, r, ns, d = zip(*batch)
        s  = torch.from_numpy(np.array(s)).float()
        ns = torch.from_numpy(np.array(ns)).float()
        a  = torch.tensor(a, dtype=torch.long).unsqueeze(1)
        r  = torch.tensor(r, dtype=torch.float32)
        d  = torch.tensor(d, dtype=torch.float32)

        q = self.model(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            target = r + self.gamma * self.target(ns).max(1)[0] * (1 - d)
        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.optimizer.step()

        self.updates += 1
        if self.updates % self.target_sync == 0:
            self.target.load_state_dict(self.model.state_dict())

    def end_episode(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

class CorrectedDQNAgent(DQNAgent):

    def __init__(
        self,
        state_size,
        action_size,
        lr=1e-3,
        gamma=0.9
    ):

        super().__init__(
            state_size,
            action_size,
            lr=lr,
            gamma=gamma
        )

    # ======================================
    # 2. TAO ACTION MASK
    # ======================================

    def make_mask(self, valid_actions):

        mask = np.zeros(
            self.action_size,
            dtype=bool
        )

        mask[valid_actions] = True

        if not mask.any():
            raise ValueError("Empty action mask")

        return mask

    # ======================================
    # 3. LUU TRANSITION VA NEXT-ACTION MASK
    # ======================================

    def remember(
        self,
        s,
        a,
        r,
        ns,
        d,
        next_valid_actions
    ):

        next_mask = self.make_mask(
            next_valid_actions
        )

        self.memory.append((
            s.copy(),
            a,
            r,
            ns.copy(),
            d,
            next_mask
        ))

    # ======================================
    # 4. MASKED TARGET Q-VALUE
    # ======================================

    @staticmethod
    def masked_max(q_values, masks):

        if not masks.any(dim=1).all():
            raise ValueError("Empty action mask")

        masked_q = q_values.masked_fill(
            ~masks,
            float("-inf")
        )

        return masked_q.max(dim=1).values

    # ======================================
    # 5. EXPERIENCE REPLAY
    # ======================================

    def replay(self, batch_size):

        batch = random.sample(
            self.memory,
            batch_size
        )

        s, a, r, ns, d, masks = zip(*batch)

        s = torch.from_numpy(
            np.asarray(s)
        ).float()

        ns = torch.from_numpy(
            np.asarray(ns)
        ).float()

        a = torch.tensor(
            a,
            dtype=torch.long
        ).unsqueeze(1)

        r = torch.tensor(
            r,
            dtype=torch.float32
        )

        d = torch.tensor(
            d,
            dtype=torch.float32
        )

        masks = torch.from_numpy(
            np.asarray(masks)
        ).bool()

        # Current Q-value
        q = self.model(s).gather(
            1, a
        ).squeeze(1)

        # Target Q-value with action mask
        with torch.no_grad():

            next_q_values = self.target(ns)

            next_q = self.masked_max(
                next_q_values,
                masks
            )

            target = (
                r
                + self.gamma
                * next_q
                * (1 - d)
            )

        # Loss
        loss = self.loss_fn(q, target)

        self.optimizer.zero_grad()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            5.0
        )

        self.optimizer.step()

        # Target network synchronization
        self.updates += 1

        if self.updates % self.target_sync == 0:

            self.target.load_state_dict(
                self.model.state_dict()
            )

        return loss.item()

class StateHistory:

    def __init__(self, seq_len, state_size):

        self.seq_len = seq_len
        self.state_size = state_size

        self.buffer = deque(
            maxlen=seq_len
        )

    def reset(self, initial_state):

        initial_state = np.asarray(
            initial_state,
            dtype=np.float32
        )

        assert initial_state.shape == (
            self.state_size,
        )

        self.buffer.clear()

        # Lap lai state dau tien
        # de du do dai chuoi
        for _ in range(self.seq_len):

            self.buffer.append(
                initial_state.copy()
            )

        return self.get()

    def append(self, state):

        state = np.asarray(
            state,
            dtype=np.float32
        )

        assert state.shape == (
            self.state_size,
        )

        self.buffer.append(
            state.copy()
        )

        return self.get()

    def get(self):

        if len(self.buffer) != self.seq_len:

            raise RuntimeError(
                "State history is not initialized"
            )

        return np.stack(
            self.buffer,
            axis=0
        ).astype(np.float32)

class TemporalHybridDQN(nn.Module):

    def __init__(
        self,
        state_size,
        action_size,
        conv_channels=32,
        hidden_size=64
    ):

        super().__init__()

        self.state_size = state_size
        self.action_size = action_size

        # Conv1D tren truc thoi gian
        self.conv1d = nn.Conv1d(
            in_channels=state_size,
            out_channels=conv_channels,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

        # GRU xu ly chuoi state
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.shared_fc = nn.Linear(
            hidden_size,
            128
        )

        self.node_head = nn.Linear(
            128,
            action_size
        )

    def forward(self, x):

        # Input:
        # [Batch, Sequence, State]

        if x.ndim != 3:

            raise ValueError(
                "Input must have shape "
                "[Batch, Sequence, State]"
            )

        if x.shape[-1] != self.state_size:

            raise ValueError(
                "Incorrect state dimension"
            )

        # [B, 8, 24] -> [B, 24, 8]
        x = x.transpose(1, 2)

        # [B, 24, 8] -> [B, 32, 8]
        x = self.relu(
            self.conv1d(x)
        )

        # [B, 32, 8] -> [B, 8, 32]
        x = x.transpose(1, 2)

        # GRU hidden state
        _, hidden = self.gru(x)

        # [1, B, 64] -> [B, 64]
        hidden = hidden[-1]

        # [B, 64] -> [B, 128]
        features = self.relu(
            self.shared_fc(hidden)
        )

        # [B, 128] -> [B, 5]
        q_values = self.node_head(
            features
        )

        return q_values

class TemporalHybridAgent:

    # ======================================
    # 1. INITIALIZATION
    # ======================================

    def __init__(
        self,
        state_size=24,
        action_size=5,
        seq_len=8,
        lr=1e-3,
        gamma=0.9,
        device=None
    ):

        self.state_size = state_size
        self.action_size = action_size
        self.seq_len = seq_len

        self.device = torch.device(
            device if device is not None
            else (
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        )

        # Main network
        self.model = TemporalHybridDQN(
            state_size,
            action_size
        ).to(self.device)

        # Target network
        self.target = TemporalHybridDQN(
            state_size,
            action_size
        ).to(self.device)

        self.target.load_state_dict(
            self.model.state_dict()
        )

        self.target.eval()

        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.loss_fn = nn.SmoothL1Loss()

        # Replay Buffer
        self.memory = deque(
            maxlen=20000
        )

        # Hyperparameters - same as V1
        self.gamma = gamma

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.985

        self.target_sync = 200

        self.updates = 0

    # ======================================
    # 2. ACTION MASK
    # ======================================

    def make_mask(self, valid_actions):

        mask = np.zeros(
            self.action_size,
            dtype=bool
        )

        mask[valid_actions] = True

        if not mask.any():

            raise ValueError(
                "Empty action mask"
            )

        return mask

    # ======================================
    # 3. ACTION SELECTION
    # ======================================

    def act(
        self,
        state_sequence,
        valid_actions,
        greedy=False
    ):

        if len(valid_actions) == 0:

            raise ValueError(
                "No valid actions"
            )

        # Exploration
        if (
            not greedy
            and np.random.rand() < self.epsilon
        ):

            return random.choice(
                valid_actions
            )

        # Exploitation
        state_tensor = torch.from_numpy(
            np.asarray(
                state_sequence,
                dtype=np.float32
            )
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():

            q_values = self.model(
                state_tensor
            )[0]

            valid_tensor = torch.tensor(
                valid_actions,
                dtype=torch.long,
                device=self.device
            )

            valid_q = q_values[
                valid_tensor
            ]

            best_index = int(
                torch.argmax(valid_q).item()
            )

        return int(
            valid_actions[best_index]
        )

    # ======================================
    # 4. REPLAY BUFFER STORAGE
    # ======================================

    def remember(
        self,
        state_sequence,
        action,
        reward,
        next_sequence,
        done,
        next_valid_actions
    ):

        expected_shape = (
            self.seq_len,
            self.state_size
        )

        state_sequence = np.asarray(
            state_sequence,
            dtype=np.float32
        )

        next_sequence = np.asarray(
            next_sequence,
            dtype=np.float32
        )

        if state_sequence.shape != expected_shape:

            raise ValueError(
                "Invalid state sequence shape"
            )

        if next_sequence.shape != expected_shape:

            raise ValueError(
                "Invalid next sequence shape"
            )

        next_mask = self.make_mask(
            next_valid_actions
        )

        self.memory.append((
            state_sequence.copy(),
            int(action),
            float(reward),
            next_sequence.copy(),
            bool(done),
            next_mask
        ))

    # ======================================
    # 5. MASKED TARGET Q
    # ======================================

    @staticmethod
    def masked_max(q_values, masks):

        if not masks.any(dim=1).all():

            raise ValueError(
                "Empty action mask"
            )

        masked_q = q_values.masked_fill(
            ~masks,
            float("-inf")
        )

        return masked_q.max(
            dim=1
        ).values

    # ======================================
    # 6. EXPERIENCE REPLAY TRAINING
    # ======================================

    def replay(self, batch_size=64):

        if len(self.memory) < batch_size:

            return None

        batch = random.sample(
            self.memory,
            batch_size
        )

        s, a, r, ns, d, masks = zip(
            *batch
        )

        # Move batch to GPU or CPU
        s = torch.as_tensor(
            np.asarray(s),
            dtype=torch.float32,
            device=self.device
        )

        ns = torch.as_tensor(
            np.asarray(ns),
            dtype=torch.float32,
            device=self.device
        )

        a = torch.tensor(
            a,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        r = torch.tensor(
            r,
            dtype=torch.float32,
            device=self.device
        )

        d = torch.tensor(
            d,
            dtype=torch.float32,
            device=self.device
        )

        masks = torch.as_tensor(
            np.asarray(masks),
            dtype=torch.bool,
            device=self.device
        )

        # Current Q-value
        self.model.train()

        current_q = self.model(s).gather(
            1, a
        ).squeeze(1)

        # Masked Target Q-value
        with torch.no_grad():

            next_q_values = self.target(ns)

            next_q = self.masked_max(
                next_q_values,
                masks
            )

            target_q = (
                r
                + self.gamma
                * next_q
                * (1 - d)
            )

        # Compute loss
        loss = self.loss_fn(
            current_q,
            target_q
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        # Backpropagation
        self.optimizer.zero_grad()

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            5.0
        )

        self.optimizer.step()

        # Target network synchronization
        self.updates += 1

        if self.updates % self.target_sync == 0:

            self.target.load_state_dict(
                self.model.state_dict()
            )

        return float(loss.item())

    # ======================================
    # 7. EPSILON DECAY
    # ======================================

    def end_episode(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon
            * self.epsilon_decay
        )
