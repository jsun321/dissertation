import math

import torch

from vmas import render_interactively
from vmas.simulator.controllers.velocity_controller import VelocityController
from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils, TorchUtils


class PolyPushScenario(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        self.reward_factor = 100
        self.lin_weight = 0.8
        self.min_dist_between_entities = 0.1
        self.x_bound = 0.8
        self.y_bound = 0.8
        self.x_spawn_bound = self.x_bound - 0.3
        self.y_spawn_bound = self.y_bound - 0.3
        self.lin_epsilon = 0.1
        self.ang_epsilon = math.radians(20)
        
        n_agents = kwargs.get("n_agents", 4)
        n_boxes = kwargs.get("n_boxes", 2)
        world = World(
            batch_dim,
            device,
            dt=0.1,
            drag=0.25,
            x_semidim=self.x_bound,
            y_semidim=self.y_bound
        )

        for i in range(n_agents):
            agent = Agent(
                name=f"agent {i}",
                collide=True,
                mass=1.0,
                shape=Sphere(radius=0.05),
                max_speed=0.2,
                color=Color.BLUE,
                u_range=1.0,
                u_multiplier=0.4,
            )
            world.add_agent(agent)

        for i in range(n_boxes):
            goal = Landmark(
                name=f"landmark {i}",
                collide=False,
                movable=False,
                shape=Box(length=0.3,width=0.1),
                color=Color.GREEN,
            )
            world.add_landmark(goal)

        self.boxes: list[Landmark] = []
        for i in range(n_boxes):
            box = Landmark(
                name=f"landmark {i}",
                collide=True,
                movable=True,
                rotatable=True,
                mass=1.0,
                shape=Box(length=0.3,width=0.1),
                color=Color.RED,
            )
            box.goal = world.landmarks[i]
            self.boxes.append(box)
            world.add_landmark(box)
        
        return world

    def reset_world_at(self, env_index = None):
        ScenarioUtils.spawn_entities_randomly(
            self.world.agents + self.world.landmarks,
            self.world,
            env_index,
            self.min_dist_between_entities,
            x_bounds=(-self.x_spawn_bound, self.x_spawn_bound),
            y_bounds=(-self.y_spawn_bound, self.y_spawn_bound),
        )

        for entity in self.world.landmarks:
            batch_dim = self.world.batch_dim if env_index is None else 1
            rot = torch.empty(batch_dim, 1, device=self.world.device).uniform_(-math.pi, math.pi)
            if env_index is not None:
                rot = rot.squeeze(0)
            entity.set_rot(rot, env_index)
        
        for box in self.boxes:
            box.lin_dist = torch.linalg.vector_norm(
                box.state.pos - box.goal.state.pos, dim=1
            )
            box.ang_dist = self.angle_diff(box.goal.state.rot, box.state.rot)

    def observation(self, agent):
        box_states = []
        for box in self.boxes:
            box_states.append(box.state.pos - agent.state.pos)
            box_states.append(box.goal.state.pos - box.state.pos)
            diff = box.goal.state.rot - box.state.rot
            box_states.append(torch.sin(2 * diff))
            box_states.append(torch.cos(2 * diff))
            box_states.append(box.state.vel)
            box_states.append(box.state.ang_vel)
        # return torch.cat([box.state.rot for box in self.boxes], dim=-1)
        return torch.cat([
            agent.state.pos,
            agent.state.vel,
            *box_states
        ], dim=-1)

    def reward(self, agent):
        if agent == self.world.agents[0]:
            self.rew = torch.zeros(self.world.batch_dim, device=self.world.device)
            for box in self.boxes:
                prev_lin_dist = box.lin_dist
                prev_ang_dist = box.ang_dist
                box.lin_dist = torch.linalg.vector_norm(
                    box.state.pos - box.goal.state.pos, dim=1
                )
                box.ang_dist = self.angle_diff(box.goal.state.rot, box.state.rot)
                self.rew += (prev_lin_dist - box.lin_dist) * self.lin_weight
                self.rew += (prev_ang_dist - box.ang_dist) * (1 - self.lin_weight)
            self.rew *= self.reward_factor
        return self.rew 

    def done(self):
        on_goal = [
            (box.lin_dist < self.lin_epsilon) & (box.ang_dist < self.ang_epsilon)
            for box in self.boxes
        ]
        return torch.stack(on_goal, dim=-1).all(dim=-1)
        # if e.any():
        #     print(e.nonzero().squeeze(-1))
        # return e

    @staticmethod
    def angle_diff(goal_rot, rot, period=math.pi):
        diff = goal_rot - rot
        return (torch.remainder(diff + period / 2, period) - period / 2).abs().squeeze(-1)


if __name__ == "__main__":
    render_interactively(PolyPushScenario(), control_two_agents=True)