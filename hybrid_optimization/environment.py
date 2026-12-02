import numpy as np
import random

TIERS = ["Gold", "Silver", "Bronze"]

DEADLINE_RANGE = {
    "Gold": (30, 80),
    "Silver": (60, 100),
    "Bronze": (100, 150)
}


class CloudEnvironment:
    def __init__(self, num_nodes=5):
        self.num_nodes = num_nodes
        self.max_queue = 20.0
        self.wait_per_task = 3.25       # ms chờ thêm cho mỗi task đang xếp hàng
        self.energy_limit = 0.35
        # node 0..3: edge (chậm, hiệu suất điện khác nhau); node 4: cloud (nhanh, tốn điện)
        self.speed      = np.array([0.7, 0.8, 0.9, 1.0, 1.6])
        self.energy_eff = np.array([0.8, 0.9, 1.0, 1.1, 1.5])
        self.drain      = np.array([0.20, 0.22, 0.25, 0.28, 0.45])  # số task xử lý xong mỗi bước
        self.reset()

    def reset(self):
        self.queue = np.zeros(self.num_nodes)
        self.violation_history = np.zeros(self.num_nodes)   # tỉ lệ vi phạm gần đây (EMA)
        return self.observe(None), {}

    def generate_task(self):
        tier = random.choice(TIERS)
        lo, hi = DEADLINE_RANGE[tier]
        return {"deadline": random.uniform(lo, hi),
                "priority": tier,
                "exec_time": random.uniform(10, 60)}

    def observe(self, task):
        if task is None:
            t = np.zeros(4); slack = np.zeros(self.num_nodes); en_ok = np.zeros(self.num_nodes)
        else:
            t = np.array([task["deadline"] / 150.0, task["exec_time"] / 60.0,
                          TIERS.index(task["priority"]) / 2.0, 1.0])
            # độ trễ dự kiến / deadline của từng node (<1 nghĩa là kịp hạn)
            slack = np.array([min(2.0, self.est_latency(task, i) / task["deadline"])
                              for i in range(self.num_nodes)])
            # node nào không vượt giới hạn năng lượng
            en_ok = np.array([float((0.004 * task["exec_time"] + 0.05) * self.energy_eff[i]
                                    <= self.energy_limit) for i in range(self.num_nodes)])
        return np.concatenate([np.minimum(self.queue / self.max_queue, 1.5),
                               self.violation_history, t, slack, en_ok]).astype(np.float32)

    def est_latency(self, task, node):
        return task["exec_time"] / self.speed[node] + self.queue[node] * self.wait_per_task

    def compute_svrs(self, task, node):
        time_risk  = min(1.0, self.est_latency(task, node) / task["deadline"])
        queue_risk = min(1.0, self.queue[node] / self.max_queue)
        hist_risk  = min(1.0, self.violation_history[node])
        return 0.5 * time_risk + 0.3 * queue_risk + 0.2 * hist_risk

    def step(self, action, task):
        latency = self.est_latency(task, action)
        energy  = (0.004 * task["exec_time"] + 0.05) * self.energy_eff[action]
        success = 1 if (latency <= task["deadline"] and energy <= self.energy_limit) else 0

        self.violation_history[action] = 0.95 * self.violation_history[action] + 0.05 * (1 - success)
        self.queue[action] += 1
        self.queue = np.maximum(0.0, self.queue - self.drain)   # các node xử lý bớt hàng đợi
        return self.observe(None), (latency, energy, success), False, False, {}

def compute_reward(latency, energy, success, tier):
    w1, w3 = {"Gold": (3, 3.0), "Silver": (2, 2.0), "Bronze": (1, 1.0)}[tier]
    return w1 * (1.0 if success else -1.0) - w3 * energy - 0.001 * latency

def valid_actions_for(env, task, threshold=0.7):
    """Lọc hành động theo SVRS; nếu node nào cũng rủi ro thì chọn node ít rủi ro nhất."""
    svrs = [env.compute_svrs(task, i) for i in range(env.num_nodes)]
    valid = [i for i in range(env.num_nodes) if svrs[i] < threshold]
    return valid if valid else [int(np.argmin(svrs))]
