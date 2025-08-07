import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding

import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import andes
from andes.utils import get_case


class env(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    def __init__(self, render_mode = "human", deterministic = False):
        self.tf = 15
        self.tstep = 1/30
        self.nn = 3
        self.N = 10

        self.deterministic = deterministic

        self.render_mode = render_mode     

        self.action_space = spaces.Box(low=-1, high=1, shape=(self.nn,))
        self.observation_space = spaces.Box(low=-10, high=10, shape=(self.N*3,))
        
        self.flag = 0
        # case path
        self.case = andes.get_case("")
        if self.deterministic:
            andes.config_logger(stream_level=50, stream=False)
        else:
            andes.config_logger(stream_level=50,stream=False, file_level=50)
        self.ss = andes.run(self.case, verbose = 50,  mp_verbose = 50, no_output=True)
        self.ss.PQ.config.p2p = 1
        self.ss.PQ.config.p2z = 0
        self.ss.PQ.config.p2i = 0
        self.ss.PQ.config.q2q = 1
        self.ss.PQ.config.q2z = 0
        self.ss.PQ.config.q2i = 0
        self.ss.TDS.init()
        self.ss.TDS.config.fixt = True
        self.ss.TDS.config.no_tqdm = 1
        self.ss.TDS.config.criteria = 0

        self.viewer = None
        self.state = None
        self.steps_beyond_done = None
        self.fig = None
        self.ax = None
        self.action_last = None
        self.flag = -1

        self.t_render = None
        self.omega_render = None
        self.power_render = None


        self.freq_print = []
        self.action_print = []
        self.reward_print = []

        # record the final frequency
        self.final_freq = []



    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.ss = andes.run(self.case, no_output=True)
        self.ss.PQ.config.p2p = 1
        self.ss.PQ.config.p2z = 0
        self.ss.PQ.config.p2i = 0
        self.ss.PQ.config.q2q = 1
        self.ss.PQ.config.q2z = 0
        self.ss.PQ.config.q2i = 0
        self.ss.TDS.init()
        self.ss.TDS.config.fixt = True
        self.ss.TDS.config.no_tqdm = 1
        self.ss.TDS.config.criteria = 0
        sum = 0
        # disturbance
        if self.deterministic:
            self.disturbance = np.array([0.5, 0.5, 0.5])
        else:
            while np.abs(sum) < 0.5:
                sign = self.np_random.choice([-1, 1], 3)
                self.disturbance = sign * self.np_random.uniform(0.3, 0.7, 3)
                sum = np.sum(self.disturbance)
        for ix in range(3):
            self.ss.Alter.amount.v[ix] = self.disturbance[ix]

        self.ss.TDS.config.tf = 1 + 1/30
        self.ss.TDS.run()
        a = np.array(self.ss.PLL2.am.v)
        dw = np.array(self.ss.PLL2.omega.v)
        dwdt = np.array(self.ss.PLL2.WO_y.v)
        a0 = np.array(self.ss.PLL2.am.v)
        dw0 = np.array(self.ss.PLL2.omega.v)
        dwdt0 = np.array(self.ss.PLL2.WO_y.v)
        self.state0 = np.hstack((a0, dw0, dwdt0))

        observation = np.hstack((a, dw, dwdt), dtype=np.float32)
        info = {"disturbance": np.array(self.ss.Alter.amount.v)}
        return observation, {}
              
    def step(self, action):
        adw = np.array(self.ss.PLL2.omega.v)[[1, 4, 7]]
        adwdt = np.array(self.ss.PLL2.WO_y.v)[[1, 4, 7]]
        action = np.clip(action, -1, 1)
        Paux = action
        for i in range(3):
            self.ss.REPCA1.paux0.v[i] = Paux[i]
        self.ss.TDS.config.tf += 1/30
        self.ss.TDS.run()
        a = np.array(self.ss.PLL2.am.v)
        dw = np.array(self.ss.PLL2.omega.v)
        dwdt = np.array(self.ss.PLL2.WO_y.v)
        dw_r = 60 * (np.array(self.ss.GENROU.omega.v)[[1, 4, 7]] - 1)
        dwdt_r = 60 * np.array(self.ss.GENROU.dwdt.v)[[1, 4, 7]]
        observation = np.hstack((a, dw, dwdt), dtype=np.float32)
        info = {"disturbance": np.array(self.ss.Alter.amount.v, dtype=np.float32)}

        reward_w = -np.sum(np.square(dw_r))
        reward_p = - np.sum(np.square(Paux))
        reward = reward_p + reward_w * 10
        if np.sum(np.abs(dw)) < 0.001:
            self.flag += 1
        else:
            self.flag = 0
        terminated = False
        if self.flag >= 30:
            terminated = True

        self.omega_idx = np.array(self.ss.GENROU.omega.a)[[1, 4, 7]]
        self.power_idx = np.array(self.ss.REPCA1.paux.a)
        self.ss.dae.ts.unpack()
        xdata = self.ss.dae.ts.t
        y1 = self.ss.dae.ts.x[:, self.omega_idx]
        y2 = self.ss.dae.ts.y[:, self.power_idx]
        self.t_render = np.array(xdata)
        self.omega_render = np.array(y1)
        self.power_render = np.array(y2)

        return observation, reward, terminated, False, {}

    # view frequency dynamics
        
    def render(self):
        if self.render_mode == "human":
            matplotlib.use('TkAgg')
            plt.ion()
        if self.fig is None:
            self.fig = plt.figure(figsize=(20, 16))

            self.ax1 = self.fig.add_subplot(2, 1, 1)

            self.ax1.set_xlim(left=0, right=np.max(self.t_render))
            self.ax1.set_ylim(auto=True)
            self.ax1.xaxis.set_tick_params(labelsize=16)
            self.ax1.yaxis.set_tick_params(labelsize=16)
            self.ax1.set_xlabel("Time [s]", fontsize=16)
            self.ax1.set_ylabel("Bus Frequency [Hz]", fontsize=16)
            self.ax1.ticklabel_format(useOffset=False)

            self.ax2 = self.fig.add_subplot(2, 1, 2)

            self.ax2.set_xlim(left=0, right=np.max(self.t_render))
            self.ax2.set_ylim(auto=True)
            self.ax2.xaxis.set_tick_params(labelsize=16)
            self.ax2.yaxis.set_tick_params(labelsize=16)
            self.ax2.set_xlabel("Time [s]", fontsize=16)
            self.ax2.set_ylabel("Active Power [p.u.]", fontsize=16)
            self.ax2.ticklabel_format(useOffset=False)

        else:
            self.ax1.clear()
            self.ax1.set_xlim(left=0, right=np.max(self.t_render))
            self.ax1.set_ylim(auto=True)
            self.ax1.set_xlabel("Time [s]", fontsize=16)
            self.ax1.set_ylabel("Bus Frequency [Hz]", fontsize=16)
            self.ax1.ticklabel_format(useOffset=False)

            self.ax2.clear()
            self.ax2.set_xlim(left=0, right=np.max(self.t_render))
            self.ax2.set_ylim(auto=True)
            self.ax2.set_xlabel("Time [s]", fontsize=16)
            self.ax2.set_ylabel("Active Power [p.u.]", fontsize=16)
            self.ax2.ticklabel_format(useOffset=False)

        for i in [0, 1, 2]:
            self.ax1.plot(self.t_render, self.omega_render[:, i]*60)

        for i in [0, 1, 2]:
            self.ax2.plot(self.t_render, self.power_render[:, i])

        if self.render_mode == "human":
            plt.pause(1e-8)

        if self.render_mode == 'rgb_array':
            self.fig.canvas.draw()

            img = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
            img = img.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))

            return img

    # def close(self):
        # plt.close()